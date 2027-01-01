// FutureCut VS Code extension: runs the futurecut CLI (JSON output) and
// surfaces findings as inline diagnostics. No analysis logic lives here;
// the CLI is the single source of truth.
const vscode = require('vscode');
const { execFile } = require('child_process');

let diagnostics;

function scan(document) {
  if (document.languageId !== 'python' || document.uri.scheme !== 'file') return;
  const command = vscode.workspace.getConfiguration('futurecut').get('command', 'futurecut');
  execFile(command, ['scan', document.uri.fsPath, '--format', 'json', '--fail-on', 'never'],
    (error, stdout) => {
      if (error && !stdout) return;
      let findings = [];
      try { findings = JSON.parse(stdout); } catch { return; }
      const severity = {
        high: vscode.DiagnosticSeverity.Error,
        medium: vscode.DiagnosticSeverity.Warning,
        low: vscode.DiagnosticSeverity.Information,
      };
      diagnostics.set(document.uri, findings.map((f) => {
        const line = Math.max((f.line || 1) - 1, 0);
        const range = document.lineAt(Math.min(line, document.lineCount - 1)).range;
        const diagnostic = new vscode.Diagnostic(
          range, `${f.title}. Fix: ${f.fix}`, severity[f.severity]);
        diagnostic.source = 'FutureCut';
        diagnostic.code = f.rule;
        return diagnostic;
      }));
    });
}

function activate(context) {
  diagnostics = vscode.languages.createDiagnosticCollection('futurecut');
  context.subscriptions.push(diagnostics);
  context.subscriptions.push(
    vscode.commands.registerCommand('futurecut.scanFile', () => {
      const editor = vscode.window.activeTextEditor;
      if (editor) scan(editor.document);
    }));
  context.subscriptions.push(
    vscode.workspace.onDidSaveTextDocument((document) => {
      if (vscode.workspace.getConfiguration('futurecut').get('runOnSave', true)) {
        scan(document);
      }
    }));
  if (vscode.window.activeTextEditor) scan(vscode.window.activeTextEditor.document);
}

function deactivate() { if (diagnostics) diagnostics.dispose(); }
module.exports = { activate, deactivate };
