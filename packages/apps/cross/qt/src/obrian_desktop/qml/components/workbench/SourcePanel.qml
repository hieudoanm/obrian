import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"
import Qt.labs.platform as Labs

// Left rail — source recording picker, output dir, run button, result card.
Card {
    id: card
    Layout.preferredWidth: 300
    Layout.fillHeight: true
    Layout.minimumHeight: 200

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        Text {
            text: "Source recording"
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.Bold
        }
        Text {
            text: workbenchCtl.recordings.length + " in library"
            color: theme.text_muted
            font.pixelSize: 10
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 80
            Layout.maximumHeight: 220
            clip: true
            spacing: 2
            model: workbenchCtl.recordings

            delegate: Rectangle {
                width: ListView.view.width
                height: 36
                radius: 7
                color: workbenchCtl.selectedId === modelData.id ? theme.hover : "transparent"
                Rectangle {
                    anchors.left: parent.left
                    anchors.verticalCenter: parent.verticalCenter
                    anchors.leftMargin: 8
                    width: 14
                    height: 14
                    radius: 4
                    color: workbenchCtl.batchIds.indexOf(modelData.id) >= 0 ? theme.accent : "transparent"
                    border.color: workbenchCtl.batchIds.indexOf(modelData.id) >= 0 ? theme.accent : theme.border
                    Text {
                        anchors.centerIn: parent
                        visible: workbenchCtl.batchIds.indexOf(modelData.id) >= 0
                        text: "✓"
                        color: theme.on_accent
                        font.pixelSize: 10
                    }
                }
                Text {
                    anchors.fill: parent
                    anchors.leftMargin: 30
                    anchors.rightMargin: 8
                    verticalAlignment: Text.AlignVCenter
                    text: modelData.name
                    color: theme.text
                    font.pixelSize: 12
                    elide: Text.ElideRight
                }
                MouseArea {
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: workbenchCtl.selectRecording(modelData.id)
                }
                MouseArea {
                    anchors.left: parent.left
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    width: 26
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: workbenchCtl.toggleBatch(modelData.id)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "recordings"
                titleText: "No recordings"
                messageText: "Import recordings first — the workbench builds on library files."
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Text {
                text: "Output:"
                color: theme.text_secondary
                font.pixelSize: 11
            }
            Text {
                text: workbenchCtl.outputDir || "default (OBrian preprocessed/)"
                color: theme.text_muted
                font.pixelSize: 10
                elide: Text.ElideMiddle
                Layout.fillWidth: true
            }
            AppButton {
                text: "…"
                kind: "ghost"
                onClicked: outDialog.open()
            }
        }

        AppButton {
            Layout.fillWidth: true
            text: workbenchCtl.busy ? "Running…" : "Run pipeline"
            enabled: workbenchCtl.selectedId !== "" && workbenchCtl.ops.length > 0 && !workbenchCtl.busy
            onClicked: workbenchCtl.run()
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            AppButton {
                text: "All"
                kind: "ghost"
                onClicked: workbenchCtl.selectAllBatch()
            }
            AppButton {
                text: "None"
                kind: "ghost"
                onClicked: workbenchCtl.clearBatch()
            }
            Item { Layout.fillWidth: true }
            AppButton {
                text: workbenchCtl.busy ? "Running…" : "Batch (" + workbenchCtl.batchIds.length + ")"
                kind: "secondary"
                enabled: workbenchCtl.batchIds.length > 0 && workbenchCtl.ops.length > 0 && !workbenchCtl.busy
                onClicked: workbenchCtl.runBatch(workbenchCtl.batchIds)
            }
        }
        AppButton {
            visible: workbenchCtl.busy
            Layout.fillWidth: true
            text: "Cancel"
            kind: "ghost"
            onClicked: workbenchCtl.cancel()
        }

        // Result summary
        Rectangle {
            visible: Object.keys(workbenchCtl.result).length > 0
            Layout.fillWidth: true
            radius: 8
            color: workbenchCtl.result.ok ? Qt.rgba(theme.success.r, theme.success.g, theme.success.b, 0.10)
                                          : Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.10)
            border.color: workbenchCtl.result.ok ? theme.success : theme.error
            implicitHeight: resCol.implicitHeight + 16
            ColumnLayout {
                id: resCol
                anchors.fill: parent
                anchors.margins: 10
                spacing: 3
                Text {
                    text: workbenchCtl.result.ok ? "Done" : "Failed"
                    color: workbenchCtl.result.ok ? theme.success : theme.error
                    font.pixelSize: 12
                    font.weight: Font.Bold
                }
                Text {
                    visible: workbenchCtl.result.ok === true
                    text: workbenchCtl.result.path || ""
                    color: theme.text_secondary
                    font.pixelSize: 10
                    elide: Text.ElideMiddle
                    Layout.fillWidth: true
                }
                Text {
                    visible: workbenchCtl.result.ok === true && workbenchCtl.result.batch === true
                    property var sum: workbenchCtl.result.summary || ({})
                    text: "Batch " + (sum.status || "") + ": " + (sum.completed || 0) + "/" + (sum.total || 0)
                        + ((sum.failed || 0) > 0 ? " · " + sum.failed + " failed" : "")
                        + ((sum.not_started || 0) > 0 ? " · " + sum.not_started + " not started" : "")
                        + ((sum.cancelled || false) ? " · Cancelled" : "")
                    color: theme.text_secondary
                    font.pixelSize: 10
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
                Text {
                    visible: workbenchCtl.result.ok === false
                    text: String(workbenchCtl.result.error || "")
                    color: theme.error
                    font.pixelSize: 10
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }
        }
    }

    Labs.FolderDialog {
        id: outDialog
        title: "Output directory"
        onAccepted: workbenchCtl.setOutputDir(selectedFolder)
    }
}
