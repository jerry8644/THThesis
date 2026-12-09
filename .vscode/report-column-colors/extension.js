const vscode = require("vscode");
const groups = require("./groups.json");

const columnGroups = new Map(
    groups.flatMap(({ columns }, group) => columns.map(column => [column, group])),
);

function fieldRanges(text) {
    const rows = [];
    let row = [];
    let start = text.charCodeAt(0) === 0xfeff ? 1 : 0;
    let quoted = false;
    let leadingSpace = true;

    for (let index = start; index < text.length; index++) {
        const char = text[index];
        if (quoted) {
            if (char === '"') {
                if (text[index + 1] === '"') index++;
                else quoted = false;
            }
            continue;
        }
        if (char === '"' && leadingSpace) {
            quoted = true;
            leadingSpace = false;
            continue;
        }
        if (char === "," || char === "\n" || char === "\r") {
            row.push([start, index]);
            if (char !== ",") {
                rows.push(row);
                row = [];
                if (char === "\r" && text[index + 1] === "\n") index++;
            }
            start = index + 1;
            leadingSpace = true;
        } else if (char !== " " && char !== "\t") {
            leadingSpace = false;
        }
    }
    if (start < text.length || row.length) {
        row.push([start, text.length]);
        rows.push(row);
    }
    return rows;
}

function columnNames(text, rows) {
    return (rows[0] || []).map(([start, end]) => text.slice(start, end).trim().replace(/^"|"$/g, ""));
}

function isReportHeader(headers) {
    return headers.includes("run_name") && headers.includes("verification_status");
}

function hasSameCsvValues(original, originalRows, updated) {
    const updatedRows = fieldRanges(updated);
    return originalRows.length === updatedRows.length && originalRows.every((row, rowIndex) => {
        const newRow = updatedRows[rowIndex];
        return row.length === newRow.length && row.every(([start, end], column) => {
            const [newStart, newEnd] = newRow[column];
            return original.slice(start, end).trim() === updated.slice(newStart, newEnd).trim();
        });
    });
}

function activate(context) {
    const styles = groups.map(({ background }) => vscode.window.createTextEditorDecorationType({
        backgroundColor: background,
        color: "#253247",
    }));
    context.subscriptions.push(...styles);
    const aligned = new WeakSet();

    async function alignActiveReport(editor) {
        const document = editor?.document;
        if (!document || document.uri.scheme !== "file" || document.languageId !== "csv"
            || !document.uri.path.endsWith("/comparison.csv") || document.isDirty || aligned.has(document)) {
            return;
        }
        const settings = vscode.workspace.getConfiguration("ththesisReportColors", document.uri);
        if (!settings.get("autoWhitespaceAlign")) return;

        const text = document.getText();
        const rows = fieldRanges(text);
        const headers = columnNames(text, rows);
        if (rows.length < 2 || !isReportHeader(headers)
            || rows.some(row => row.length !== headers.length || row.some(([start, end]) => /[\r\n]/.test(text.slice(start, end))))) {
            return;
        }
        const rainbow = vscode.extensions.getExtension("mechatroner.rainbow-csv");
        if (!rainbow) return;

        aligned.add(document);
        const version = document.version;
        try {
            await rainbow.activate();
            if (editor !== vscode.window.activeTextEditor || document.version !== version || document.isDirty) {
                aligned.delete(document);
                return;
            }
            await vscode.commands.executeCommand("rainbow-csv.Align");
            if (document.isDirty && document.version === version + 1
                && hasSameCsvValues(text, rows, document.getText())) {
                if (!await document.save()) {
                    vscode.window.showWarningMessage("comparison.csv 已對齊，但 VS Code 無法自動儲存。");
                }
            }
            if (editor === vscode.window.activeTextEditor) {
                await vscode.commands.executeCommand("rainbow-csv.VirtualAlign");
            }
        } catch (error) {
            aligned.delete(document);
            console.warn("THThesis CSV alignment failed", error);
        }
    }

    function update(editor) {
        const document = editor.document;
        if (!document.uri.path.endsWith("/comparison.csv")) return;

        const ranges = groups.map(() => []);
        if (vscode.workspace.getConfiguration("ththesisReportColors", document.uri).get("enabled")) {
            const text = document.getText();
            const rows = fieldRanges(text);
            const headers = columnNames(text, rows);
            const assignments = headers.map(header => columnGroups.get(header));
            if (isReportHeader(headers)) {
                for (const row of rows) {
                    if (row.length !== headers.length) continue;
                    for (const [index, [start, end]] of row.entries()) {
                        const group = assignments[index];
                        if (group === undefined) continue;
                        const next = row[index + 1];
                        const stop = next && (assignments[index + 1] === group || start === end) ? next[0] : end;
                        if (start < stop) ranges[group].push(new vscode.Range(document.positionAt(start), document.positionAt(stop)));
                    }
                }
            }
        }
        styles.forEach((style, index) => editor.setDecorations(style, ranges[index]));
    }

    const refresh = () => vscode.window.visibleTextEditors.forEach(update);
    context.subscriptions.push(
        vscode.window.onDidChangeVisibleTextEditors(refresh),
        vscode.window.onDidChangeActiveTextEditor(alignActiveReport),
        vscode.workspace.onDidOpenTextDocument(document => {
            const editor = vscode.window.activeTextEditor;
            if (editor?.document === document) void alignActiveReport(editor);
        }),
        vscode.workspace.onDidChangeTextDocument(({ document }) => {
            vscode.window.visibleTextEditors.filter(editor => editor.document === document).forEach(update);
        }),
        vscode.workspace.onDidChangeConfiguration(event => {
            if (event.affectsConfiguration("ththesisReportColors.enabled")) refresh();
            if (event.affectsConfiguration("ththesisReportColors.autoWhitespaceAlign")) {
                void alignActiveReport(vscode.window.activeTextEditor);
            }
        }),
    );
    refresh();
    void alignActiveReport(vscode.window.activeTextEditor);
}

module.exports = { activate };
