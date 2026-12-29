import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"
import Qt.labs.platform as Labs

// Left rail — registered dataset roots with add/remove actions.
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
                text: "Datasets"
                color: theme.text
                font.pixelSize: 15
                font.weight: Font.Bold
            }
            Item { Layout.fillWidth: true }
            Text {
                text: datasetsCtl.countText
                color: theme.text_secondary
                font.pixelSize: 11
            }
            AppButton {
                visible: datasetsCtl.detailVisible
                text: "Rescan"
                kind: "ghost"
                onClicked: datasetsCtl.rescanDataset(datasetsCtl.selectedId)
            }
            AppButton {
                text: "Add"
                kind: "ghost"
                iconName: "models"
                onClicked: folderDialog.open()
            }
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 2
            model: datasetsCtl.datasets

            delegate: Rectangle {
                width: ListView.view.width
                height: 44
                radius: 7
                color: datasetsCtl.detailVisible && modelData.id === datasetsCtl.selectedId
                       ? theme.hover : "transparent"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 6
                    spacing: 8

                    Icon {
                        name: "datasets"
                        iconSize: 15
                        color: modelData.kind === "bids" ? theme.accent : theme.text_secondary
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1
                        Text {
                            text: modelData.name
                            color: theme.text
                            font.pixelSize: 12
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.kind === "bids" ? "BIDS dataset" : "Folder"
                            color: theme.text_secondary
                            font.pixelSize: 10
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                    Icon {
                        name: "chevron-right"
                        iconSize: 12
                        color: theme.text_secondary
                        visible: modelData.kind !== "bids"
                    }
                    Item {
                        width: 22; height: 22
                        Rectangle {
                            anchors.centerIn: parent
                            width: 20; height: 20
                            radius: 5
                            color: rmArea.containsMouse
                                   ? Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.14)
                                   : "transparent"
                            Text {
                                anchors.centerIn: parent
                                text: "×"
                                color: rmArea.containsMouse ? theme.error : theme.text_secondary
                                font.pixelSize: 13
                            }
                            MouseArea {
                                id: rmArea
                                anchors.fill: parent
                                hoverEnabled: true
                                cursorShape: Qt.PointingHandCursor
                                onClicked: datasetsCtl.removeDataset(modelData.id)
                            }
                        }
                    }
                }

                MouseArea {
                    anchors.fill: parent
                    anchors.rightMargin: 34
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: datasetsCtl.selectDataset(modelData.id)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "datasets"
                titleText: "No datasets"
                messageText: "Add a folder — BIDS or plain — to browse its files and view NIfTI volumes."
                actionText: "Add folder"
                onActionClicked: folderDialog.open()
            }
        }
    }

    Labs.FolderDialog {
        id: folderDialog
        title: "Add dataset folder"
        onAccepted: datasetsCtl.addDataset(selectedFolder)
    }
}
