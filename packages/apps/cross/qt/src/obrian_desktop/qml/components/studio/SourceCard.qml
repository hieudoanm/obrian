import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"
import Qt.labs.platform as Labs

// Left rail — saved results + library recordings + arbitrary file picker.
Card {
    id: card
    Layout.preferredWidth: 300
    Layout.fillHeight: true
    Layout.minimumHeight: 200

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Visualize"
                color: theme.text
                font.pixelSize: 15
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            AppButton {
                text: "Open…"
                kind: "ghost"
                iconName: "models"
                onClicked: fileDialog.open()
            }
        }
        Text {
            text: studioCtl.selected || "Nothing selected"
            color: theme.text_muted
            font.pixelSize: 10
            elide: Text.ElideMiddle
            Layout.fillWidth: true
        }

        // Compare-with chip + picker
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            visible: studioCtl.compareName !== ""
            Icon { name: "studio"; iconSize: 12; color: theme.accent }
            Text {
                text: "vs " + studioCtl.compareName
                color: theme.accent
                font.pixelSize: 10
                elide: Text.ElideMiddle
                Layout.fillWidth: true
            }
            AppButton {
                text: "✕"
                kind: "ghost"
                padding: 2
                onClicked: studioCtl.clearCompare()
            }
        }
        AppButton {
            text: studioCtl.compareName !== "" ? "Change compare file…" : "Compare with…"
            kind: "ghost"
            iconName: "studio"
            Layout.fillWidth: true
            enabled: studioCtl.selected !== ""
            onClicked: compareDialog.open()
        }
        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 2
            model: studioCtl.files

            delegate: Rectangle {
                width: ListView.view.width
                height: 34
                radius: 7
                color: studioCtl.selected === modelData.path ? theme.hover : "transparent"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 8
                    spacing: 8
                    Icon {
                        name: modelData.kind === "result" ? "experiments" : "recordings"
                        iconSize: 13
                        color: theme.text_secondary
                    }
                    Text {
                        text: modelData.name
                        color: theme.text
                        font.pixelSize: 11
                        elide: Text.ElideMiddle
                        Layout.fillWidth: true
                    }
                }
                MouseArea {
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: studioCtl.selectFile(modelData.path)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "studio"
                titleText: "Nothing to show"
                messageText: "Saved .obrian results, .npz arrays and recordings appear here — or open any file."
            }
        }
    }

    Labs.FileDialog {
        id: fileDialog
        title: "Open file to visualise"
        onAccepted: studioCtl.render(selectedFile)
    }

    Labs.FileDialog {
        id: compareDialog
        title: "Open comparison file"
        onAccepted: studioCtl.setCompareFile(selectedFile)
    }
}
