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

        Text {
            visible: datasetsCtl.detail.scanning
            text: "Scanning dataset…"
            color: theme.text_secondary
            font.pixelSize: 11
        }
    }
}
