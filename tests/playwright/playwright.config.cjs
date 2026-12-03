const { defineConfig } = require('@playwright/test');
const path = require('node:path');

if (!process.env.EC_PW_RUN_DIR || !process.env.EC_PW_PYTHON) {
  throw new Error('Usa python tests/run_playwright.py para preparar el entorno aislado.');
}
const runDir = process.env.EC_PW_RUN_DIR;
module.exports = defineConfig({
  testDir: __dirname,
  testMatch: 'cases.spec.cjs',
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: Number(process.env.EC_PW_TIMEOUT_MS || 900000),
  expect: { timeout: 30000 },
  outputDir: path.join(runDir, 'browser'),
  reporter: [
    ['list'],
    ['html', { outputFolder: path.join(runDir, 'report'), open: 'never' }],
    ['json', { outputFile: path.join(runDir, 'results.json') }],
  ],
  use: {
    browserName: 'chromium',
    headless: process.env.EC_PW_HEADED !== '1',
    viewport: { width: 1440, height: 1000 },
    acceptDownloads: true,
    actionTimeout: 30000,
    navigationTimeout: 60000,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
});
