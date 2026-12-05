const { test: base, expect } = require('@playwright/test');
const fs = require('node:fs');
const path = require('node:path');
const net = require('node:net');
const crypto = require('node:crypto');
const { spawn, spawnSync, execFile } = require('node:child_process');
const { promisify } = require('node:util');
const execute = promisify(execFile);
const python = process.env.EC_PW_PYTHON;
const helper = path.join(__dirname, 'sandbox.py');
const json = file => JSON.parse(fs.readFileSync(file, 'utf8'));
const hash = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');

async function freePort() {
  const socket = net.createServer();
  await new Promise((resolve, reject) => {
    socket.once('error', reject);
    socket.listen(0, '127.0.0.1', resolve);
  });
  const port = socket.address().port;
  await new Promise(resolve => socket.close(resolve));
  return port;
}

const test = base.extend({
  app: async ({}, use, info) => {
    const id = info.title.match(/^PW\d+/)[0];
    const directory = path.join(process.env.EC_PW_RUN_DIR, id);
    const app = path.join(directory, 'app');
    fs.mkdirSync(directory, { recursive: true });
    const seed = ['PW02', 'PW05'].includes(id) ? 'run' : id === 'PW04' ? 'processed' : 'none';
    try {
      const prepared = await execute(python, ['-X', 'utf8', helper, 'prepare', app, '--seed', seed], {
        env: process.env, timeout: Number(process.env.EC_PW_TIMEOUT_MS), maxBuffer: 8 * 1024 * 1024,
      });
      fs.writeFileSync(path.join(directory, 'preparation.log'), prepared.stdout + prepared.stderr);
    } catch (error) {
      fs.writeFileSync(path.join(directory, 'preparation.log'),
        String(error.stdout || '') + String(error.stderr || '') + '\n' + error.message);
      throw error;
    }
    const port = await freePort();
    const log = fs.openSync(path.join(directory, 'streamlit.log'), 'w');
    const server = spawn(python, ['-X', 'utf8', '-m', 'streamlit', 'run', 'src/app.py',
      '--server.address=127.0.0.1', `--server.port=${port}`, '--server.headless=true',
      '--server.fileWatcherType=none', '--browser.gatherUsageStats=false'], {
      cwd: app,
      env: { ...process.env, PYTHONPATH: app, PYTHONDONTWRITEBYTECODE: '1' },
      stdio: ['ignore', log, log], windowsHide: true,
    });
    let spawnError;
    server.on('error', error => { spawnError = error; });
    fs.closeSync(log);
    try {
      const url = `http://127.0.0.1:${port}`;
      await expect.poll(async () => {
        if (spawnError) throw spawnError;
        if (server.exitCode !== null) throw new Error(`Streamlit terminó: ${server.exitCode}. Revisa streamlit.log`);
        try { return (await fetch(`${url}/_stcore/health`)).status; } catch { return 0; }
      }, { timeout: 60000 }).toBe(200);
      await use({ path: app, directory, url, verify: async (mode, download) => {
        const args = ['-X', 'utf8', helper, mode, app];
        if (download) args.push('--download', download);
        await execute(python, args, { env: process.env, timeout: 60000 });
      } });
    } finally {
      if (server.exitCode === null && server.pid) {
        if (process.platform === 'win32') {
          spawnSync('taskkill', ['/PID', String(server.pid), '/T', '/F'], { windowsHide: true });
        } else {
          server.kill('SIGTERM');
        }
      }
    }
  },
});

async function navigate(page, section) {
  await page.getByTestId('stSidebar').getByRole('button', { name: section, exact: false }).click();
  await expect(page.getByTestId('stSidebar').getByRole('button', { name: section, exact: false })).toBeDisabled();
  await expect(page.getByTestId('stException')).toHaveCount(0);
}

function metric(page, label) {
  return page.getByTestId('stMetric').filter({
    has: page.getByTestId('stMetricLabel').getByText(label, { exact: true }),
  }).getByTestId('stMetricValue');
}

async function evidence(page, app, name, info) {
  const file = path.join(app.directory, `${name}.png`);
  await page.screenshot({ path: file, fullPage: true });
  await info.attach(name, { path: file, contentType: 'image/png' });
}

async function openStoredRun(page, app) {
  await page.goto(app.url);
  await navigate(page, 'Resultados');
  const seed = json(path.join(app.directory, 'seed_run.json'));
  // Solo hay una ejecución en la copia de PW02/PW05.
  await expect(page.getByRole('combobox', { name: 'Selecciona una ejecucion', exact: true }))
    .toHaveValue(new RegExp(seed.run_id));
  await expect(metric(page, 'Clusters')).toHaveText('13');
  await expect(metric(page, 'Evaluadas')).toHaveText('1706/1706');
  await expect(metric(page, 'Cobertura')).toHaveText('100.0%');
  return seed;
}

test('PW01 - advertencia de cuatro columnas ausentes', async ({ page, app }, info) => {
  await page.goto(app.url);
  await navigate(page, 'Preprocesamiento');
  // El radio nativo queda cubierto por el control visual de Streamlit.
  await page.getByText('Dataset cargado', { exact: true }).click();
  await expect(page.getByRole('radio', { name: 'Dataset cargado', exact: true })).toBeChecked();
  await page.locator('input[type=file]').setInputFiles(path.join(app.directory, 'missing_columns.csv'));
  await expect(metric(page, 'Variables contempladas')).toHaveText('36/40');
  await expect(metric(page, 'Cobertura').last()).toHaveText('90.0%');
  await expect(page.getByText(/El dataset no contiene todas las variables base contempladas/)).toBeVisible();
  await page.getByRole('tab', { name: 'Faltantes', exact: true }).click();
  await expect(page.getByRole('button', { name: 'Ejecutar pipeline', exact: false })).toBeEnabled();
  await expect(page.getByTestId('stException')).toHaveCount(0);
  await evidence(page, app, 'PW01_columnas_ausentes', info);
});

test('PW02 - consulta de resultados almacenados sin recalcular', async ({ page, app }, info) => {
  const seed = json(path.join(app.directory, 'seed_run.json'));
  const files = [path.join(app.path, 'data/processed/lapop_bolivia_2023_processed.csv'),
    path.join(app.path, `results/metrics/${seed.run_id}.json`),
    path.join(app.path, `results/assignments/${seed.run_id}.csv`)];
  const before = files.map(hash);
  await openStoredRun(page, app);
  await expect(page.getByRole('button', { name: 'Descargar valores CSV', exact: false })).toBeEnabled();
  await evidence(page, app, 'PW02_resultados_guardados', info);
  expect(files.map(hash)).toEqual(before);
  expect(fs.readdirSync(path.join(app.path, 'results/metrics')).filter(x => x.endsWith('.json'))).toHaveLength(1);
});

test('PW03 - flujo completo LAPOP y tres algoritmos canónicos', async ({ page, app }, info) => {
  await page.goto(app.url);
  await navigate(page, 'Preprocesamiento');
  await expect(metric(page, 'Variables contempladas')).toHaveText('40/40');
  await page.getByRole('button', { name: 'Ejecutar pipeline', exact: false }).click();
  const feedback = page.getByRole('dialog');
  await expect(feedback).toContainText('Preprocesamiento completado', { timeout: 180000 });
  await feedback.getByRole('button', { name: 'Entendido', exact: false }).click();
  await expect(page.getByText('Resultado del preprocesamiento', { exact: true })).toBeVisible();
  await evidence(page, app, 'PW03_preprocesamiento', info);
  await navigate(page, 'Ejecución');
  await page.getByRole('button', { name: 'Usar canonicas en todos', exact: false }).click();
  await page.getByRole('button', { name: 'Ejecutar seleccion', exact: false }).click();
  await expect(page.getByRole('dialog')).toContainText(/completada|completados/, {
    timeout: Math.max(30000, Number(process.env.EC_PW_TIMEOUT_MS) - 60000),
  });
  await page.getByRole('dialog').getByRole('button', { name: 'Entendido', exact: false }).click();
  await app.verify('pipeline');
  await navigate(page, 'Resultados');
  const runs = json(path.join(app.directory, 'verified_pipeline.json')).runs;
  for (const run of runs) {
    await page.getByRole('combobox', { name: 'Selecciona una ejecucion', exact: true }).click();
    await page.getByRole('option').filter({ hasText: run.run_id }).click();
    await expect(metric(page, 'Clusters')).toHaveText(String(run.n_clusters));
    await expect(metric(page, 'Ruido')).toHaveText(String(run.n_noise));
    await expect(metric(page, 'Evaluadas')).toHaveText(`${1706 - run.n_noise}/1706`);
    await expect(page.getByTestId('stException')).toHaveCount(0);
    await evidence(page, app, `PW03_${run.algorithm.replace(/[^a-z0-9]/gi, '_')}`, info);
  }
});

test('PW04 - borrador, guardado y persistencia dentro de la sesión', async ({ page, app }, info) => {
  await page.goto(app.url);
  await navigate(page, 'Ponderación');
  const file = path.join(app.path, 'src/weighting/schemas/feature_weights.json');
  const original = json(file).features.ocupoit;
  const before = hash(file);
  const slider = page.getByRole('slider', { name: /Clase ocupacional/ });
  await slider.focus();
  await slider.press('ArrowLeft');
  await expect(slider).toHaveValue(String(Number((original - 0.05).toFixed(2))));
  expect(hash(file)).toBe(before);
  await page.getByRole('button', { name: 'Guardar esquema', exact: false }).click();
  await expect.poll(() => json(file).features.ocupoit).toBeCloseTo(original - 0.05, 8);
  await navigate(page, 'Preprocesamiento');
  await navigate(page, 'Ponderación');
  await expect(page.getByRole('slider', { name: /Clase ocupacional/ })).toHaveValue(String(Number((original - 0.05).toFixed(2))));
  await evidence(page, app, 'PW04_peso_guardado', info);
  await page.getByRole('button', { name: 'Restaurar valores por defecto', exact: false }).click();
  await expect.poll(() => json(file).features.ocupoit).toBe(original);
  await navigate(page, 'Configuración');
  const k = page.getByRole('spinbutton', { name: 'Número de clusters (k)', exact: true });
  await expect(k).toHaveValue('13');
  await k.fill('12');
  await k.press('Enter');
  await expect(page.getByText(/Guardado: 13.*En edición: 12/)).toBeVisible();
  await evidence(page, app, 'PW04_parametro_borrador', info);
  await navigatePending(page, 'Ejecución');
  await navigate(page, 'Configuración');
  await expect(k).toHaveValue('12');
  await page.getByRole('button', { name: 'Guardar configuración activa', exact: false }).click();
  await expect(page.getByRole('dialog')).toContainText('Configuración activa guardada');
  await page.getByRole('dialog').getByRole('button', { name: 'Entendido', exact: false }).click();
  await navigate(page, 'Ejecución');
  await navigate(page, 'Configuración');
  await expect(k).toHaveValue('12');
  await expect(page.getByText(/Guardado: 13.*En edición: 12/)).toHaveCount(0);
  await evidence(page, app, 'PW04_parametro_guardado', info);
});

async function navigatePending(page, section) {
  await page.getByTestId('stSidebar').getByRole('button', { name: section, exact: false }).click();
  await expect(page.getByRole('dialog')).toContainText('Cambios sin guardar');
  await page.getByRole('button', { name: 'Continuar sin guardar', exact: false }).click();
  await expect(page.getByTestId('stSidebar').getByRole('button', { name: section, exact: false })).toBeDisabled();
}

test('PW05 - descarga CSV y contraste independiente de sus valores', async ({ page, app }, info) => {
  const seed = await openStoredRun(page, app);
  const received = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Descargar valores CSV', exact: false }).click();
  const download = await received;
  expect(await download.failure()).toBeNull();
  const target = path.join(app.directory, path.basename(download.suggestedFilename()));
  await download.saveAs(target);
  await app.verify('export', target);
  await evidence(page, app, 'PW05_exportacion', info);
  await info.attach('verificacion_csv', { path: path.join(app.directory, 'verified_export.json'), contentType: 'application/json' });
  const assignmentsPath = path.join(app.path, 'results', 'assignments', `${seed.run_id}.csv`);
  const assignmentsEvent = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Descargar asignaciones CSV', exact: false }).click();
  const assignmentsDownload = await assignmentsEvent;
  expect(await assignmentsDownload.failure()).toBeNull();
  expect(assignmentsDownload.suggestedFilename()).toBe(`${seed.run_id}_asignaciones.csv`);
  const assignmentsTarget = path.join(app.directory, assignmentsDownload.suggestedFilename());
  await assignmentsDownload.saveAs(assignmentsTarget);
  expect(fs.readFileSync(assignmentsTarget)).toEqual(fs.readFileSync(assignmentsPath));
  await info.attach('asignaciones_csv', { path: assignmentsTarget, contentType: 'text/csv' });

  fs.unlinkSync(assignmentsPath);
  await page.reload();
  await expect(page.getByText('No se encuentra el archivo de asignaciones de esta ejecución.')).toBeVisible();
  await expect(page.getByTestId('stException')).toHaveCount(0);
  expect(fs.existsSync(assignmentsPath)).toBe(false);
  await evidence(page, app, 'PW05_asignaciones_ausentes', info);
});
