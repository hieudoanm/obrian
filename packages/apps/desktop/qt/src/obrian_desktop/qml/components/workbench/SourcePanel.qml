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
                Text {
                    anchors.fill: parent
                    anchors.leftMargin: 10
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
