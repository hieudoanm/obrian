import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform as Labs
import ".."

// Batch run — one installed model over a checked set of recordings.
Card {
    id: card
    Layout.fillWidth: true

    property int recHeight: Math.min(180, Math.max(60, experimentsCtl.batchRecordings.length * 30))

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Batch run — " + experimentsCtl.batchCount + " recording(s)"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.DemiBold
                Layout.fillWidth: true
            }
            AppButton {
                text: experimentsCtl.batchRunning ? "Running…" : "Run batch"
                iconName: "experiments"
                enabled: !experimentsCtl.batchRunning
                onClicked: experimentsCtl.runBatch()
            }
            AppButton {
                text: "Cancel"
                kind: "danger"
                visible: experimentsCtl.batchRunning
                onClicked: experimentsCtl.cancelBatch()
            }
        }

        // Recording checklist
        ListView {
            Layout.fillWidth: true
            Layout.preferredHeight: card.recHeight
            clip: true
            spacing: 2
            model: experimentsCtl.batchRecordings

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: 28
                radius: 6
                color: hover.containsMouse ? theme.hover : "transparent"
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 6
                    spacing: 8
                    CheckBox {
                        checked: modelData.selected
                        onClicked: experimentsCtl.toggleBatchRecording(modelData.id)
                    }
                    Text {
                        text: modelData.name
                        color: theme.text
                        font.pixelSize: 12
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                }
                MouseArea {
                    id: hover
                    anchors.fill: parent
                    hoverEnabled: true
                    onClicked: experimentsCtl.toggleBatchRecording(modelData.id)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                visible: experimentsCtl.batchRecordings.length === 0
                iconName: "recordings"
                titleText: "No recordings"
                messageText: "Import recordings in the Recordings page first."
            }
        }

        RowLayout {
            spacing: 6
            AppButton {
                text: "All"
                kind: "ghost"
                onClicked: experimentsCtl.selectAllBatchRecordings()
            }
            AppButton {
                text: "None"
                kind: "ghost"
                onClicked: experimentsCtl.clearBatchRecordings()
            }
        }

        // Model / device / output
        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            ColumnLayout {
                spacing: 4
                Layout.fillWidth: true
                Text { text: "Model"; color: theme.text_muted; font.pixelSize: 11; font.weight: Font.DemiBold }
                ComboBox {
                    id: modelCombo
                    Layout.fillWidth: true
                    model: experimentsCtl.batchModels
                    textRole: "name"
                    valueRole: "id"
                    onActivated: function(index) { experimentsCtl.setBatchModel(currentValue) }
                    Component.onCompleted: currentIndex = -1
                    contentItem: Text {
                        text: parent.displayText
                        color: parent.currentIndex >= 0 ? theme.text : theme.text_muted
                        font.pixelSize: 12
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 10
                    }
                    background: Rectangle { radius: 7; color: theme.bg; border.color: theme.border }
                }
            }
            ColumnLayout {
                spacing: 4
                Layout.fillWidth: true
                Text { text: "Device"; color: theme.text_muted; font.pixelSize: 11; font.weight: Font.DemiBold }
                ComboBox {
                    Layout.fillWidth: true
                    model: ["auto", "cpu", "mps", "cuda"]
                    currentIndex: Math.max(0, ["auto", "cpu", "mps", "cuda"].indexOf(experimentsCtl.batchDevice))
                    onActivated: function(index) { experimentsCtl.setBatchDevice(currentText) }
                    contentItem: Text {
                        text: parent.displayText; color: theme.text; font.pixelSize: 12
                        verticalAlignment: Text.AlignVCenter; leftPadding: 10
                    }
                    background: Rectangle { radius: 7; color: theme.bg; border.color: theme.border }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Input {
                id: outInput
                Layout.fillWidth: true
                placeholderText: "Output directory for .obrian bundles"
                text: experimentsCtl.batchOutput
                onEditingFinished: experimentsCtl.setBatchOutput(text)
            }
            AppButton {
                text: "…"
                kind: "ghost"
                onClicked: outDialog.open()
            }
        }

        // Last batch results
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            visible: experimentsCtl.batchRows.length > 0
            Text {
                text: "Last batch — " + experimentsCtl.batchSummary
                color: theme.text_secondary
                font.pixelSize: 11
                font.weight: Font.DemiBold
            }
            Repeater {
                model: experimentsCtl.batchRows
                delegate: RowLayout {
                    required property var modelData
                    Layout.fillWidth: true
                    spacing: 8
                    Text {
                        property string glyph: ({
                            "completed": "✓", "failed": "✗", "skipped": "–",
                            "not_started": "·", "cancelled": "!"
                        })[modelData.item_status] || "?"
                        property color col: modelData.item_status === "completed" ? theme.text
                            : modelData.item_status === "failed" ? theme.error
                            : theme.text_muted
                        text: glyph + " " + modelData.recording + " (" + modelData.item_status.replace("_", " ") + ")"
                        color: col
                        font.pixelSize: 11
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.elapsed_s + "s"
                        color: theme.text_muted
                        font.pixelSize: 10
                    }
                    Text {
                        text: modelData.status === "ok" ? modelData.path.split("/").pop() : modelData.error
                        color: theme.text_muted
                        font.pixelSize: 10
                        elide: Text.ElideMiddle
                        Layout.maximumWidth: 260
                    }
                }
            }
        }
    }

    Labs.FolderDialog {
        id: outDialog
        title: "Batch output directory"
        onAccepted: {
            experimentsCtl.setBatchOutput(selectedFolder)
            outInput.text = selectedFolder
        }
    }
}
