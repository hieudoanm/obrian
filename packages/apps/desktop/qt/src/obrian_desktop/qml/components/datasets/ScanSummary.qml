import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Scan summary card — BIDS/plain metadata for the selected dataset.
Card {
    id: card
    Layout.fillWidth: true
    implicitHeight: col.implicitHeight + 28

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Text {
                text: datasetsCtl.detail.name || "Dataset"
                color: theme.text
                font.pixelSize: 15
                font.weight: Font.Bold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Rectangle {
                visible: datasetsCtl.detail.is_bids
                radius: 8
                color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.15)
                border.color: theme.accent
                implicitWidth: bidsRow.implicitWidth + 14
                implicitHeight: 20
                Row {
                    id: bidsRow
                    anchors.centerIn: parent
                    spacing: 4
                    Text { text: "BIDS"; color: theme.accent; font.pixelSize: 10; font.weight: Font.Bold; anchors.verticalCenter: parent.verticalCenter }
                    Text {
                        text: datasetsCtl.detail.bids_version ? "v" + datasetsCtl.detail.bids_version : ""
                        color: theme.accent; font.pixelSize: 10
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
            BusyIndicator {
                visible: datasetsCtl.detail.scanning
                running: visible
                implicitWidth: 18; implicitHeight: 18
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 18
            Repeater {
                model: [
                    { label: "Subjects", value: datasetsCtl.detail.subjects.length },
                    { label: "Sessions", value: datasetsCtl.detail.sessions.length },
                    { label: "Tasks", value: datasetsCtl.detail.tasks.length },
                    { label: "Runs", value: datasetsCtl.detail.runs.length },
                    { label: "Files", value: datasetsCtl.detail.n_files }
                ]
                delegate: ColumnLayout {
                    spacing: 1
                    Text { text: modelData.value; color: theme.text; font.pixelSize: 16; font.weight: Font.Bold }
                    Text { text: modelData.label; color: theme.text_muted; font.pixelSize: 10 }
                }
            }
            Item { Layout.fillWidth: true }
            Repeater {
                model: Object.keys(datasetsCtl.detail.modalities || {})
                delegate: Chip {
                    chipText: modelData + " ×" + datasetsCtl.detail.modalities[modelData]
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Text {
                visible: datasetsCtl.detail.truncated || datasetsCtl.detail.cancelled
                text: datasetsCtl.detail.cancelled ? "Scan cancelled — partial index."
                      : "Index truncated at traversal limits — partial inventory."
                color: theme.warning
                font.pixelSize: 11
            }
            Item { Layout.fillWidth: true }
            Text {
                visible: datasetsCtl.detail.n_duplicates > 0 || datasetsCtl.detail.n_missing > 0
                text: (datasetsCtl.detail.n_duplicates > 0 ? datasetsCtl.detail.n_duplicates + " duplicate hints · " : "")
                      + (datasetsCtl.detail.n_missing > 0 ? datasetsCtl.detail.n_missing + " empty subject dirs" : "")
                color: theme.warning
                font.pixelSize: 11
            }
        }

        Text {
            visible: datasetsCtl.detail.scanning
            text: datasetsCtl.detail.verifying ? "Verifying cached index…" : "Scanning dataset…"
            color: theme.text_secondary
            font.pixelSize: 11
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Text {
                text: "BIDS validation"
                color: theme.text
                font.pixelSize: 12
                font.weight: Font.Bold
            }
            Item { Layout.fillWidth: true }
            Text {
                visible: datasetsCtl.validation.status !== ""
                text: {
                    var v = datasetsCtl.validation;
                    if (v.running) return "running…";
                    var label = { valid: "Valid", warnings: "Valid with warnings",
                                  invalid: "Invalid", not_bids: "Not BIDS",
                                  unavailable: "Unavailable" }[v.status] || v.status;
                    return label + (v.n_errors ? " — " + v.n_errors + " errors" : "")
                           + (v.n_warnings ? ", " + v.n_warnings + " warnings" : "");
                }
                color: {
                    var s = datasetsCtl.validation.status;
                    return s === "valid" ? theme.success
                         : (s === "warnings" || s === "invalid") ? theme.warning
                         : theme.text_secondary;
                }
                font.pixelSize: 11
            }
            AppButton {
                text: datasetsCtl.validation.running ? "Validating…" : "Validate"
                kind: "ghost"
                enabled: !datasetsCtl.validation.running
                onClicked: datasetsCtl.validateDataset()
            }
        }
        Text {
            visible: datasetsCtl.validation.validator !== "" && !datasetsCtl.validation.running
            text: datasetsCtl.validation.validator
            color: theme.text_muted
            font.pixelSize: 10
        }
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 2
            visible: (datasetsCtl.validation.findings || []).length > 0
            Repeater {
                model: (datasetsCtl.validation.findings || []).slice(0, 8)
                delegate: Text {
                    Layout.fillWidth: true
                    text: "• [" + (modelData.severity === "error" ? "error" : "warn") + "] "
                          + modelData.path + (modelData.field ? " — " + modelData.field : "")
                          + ": " + modelData.message
                    color: modelData.severity === "error" ? theme.error : theme.warning
                    font.pixelSize: 10
                    wrapMode: Text.WrapAnywhere
                }
            }
            Text {
                visible: datasetsCtl.validation.n_findings > 8
                text: "…and " + (datasetsCtl.validation.n_findings - 8) + " more findings"
                color: theme.text_muted
                font.pixelSize: 10
            }
        }
    }
}
