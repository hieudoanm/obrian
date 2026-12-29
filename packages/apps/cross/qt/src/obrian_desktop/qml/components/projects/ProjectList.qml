import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Project list — select, create. Delete/export live in the detail column.
Card {
    id: card
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 160

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Projects"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            Text {
                text: projectsCtl.projects.length + ""
                color: theme.text_muted
                font.pixelSize: 11
            }
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 2
            model: projectsCtl.projects

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: 44
                radius: 7
                color: modelData.id === projectsCtl.selectedId ? theme.hover : "transparent"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 6
                    spacing: 8
                    Icon {
                        name: "recordings"
                        iconSize: 15
                        color: theme.text_secondary
                    }
                    ColumnLayout {
                        spacing: 0
                        Layout.fillWidth: true
                        Text {
                            text: modelData.name
                            color: theme.text
                            font.pixelSize: 12
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.n_items + " items · " +
                                  new Date(modelData.updated_at * 1000).toLocaleDateString()
                            color: theme.text_muted
                            font.pixelSize: 10
                        }
                    }
                }
                MouseArea {
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: projectsCtl.selectProject(modelData.id)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                visible: projectsCtl.projects.length === 0
                iconName: "recordings"
                titleText: "No projects yet"
                messageText: "Create one to group recordings, datasets and benchmark runs."
            }
        }

        AppButton {
            id: newBtn
            text: "New project"
            iconName: "recordings"
            Layout.fillWidth: true
            onClicked: card.newProjectRequested()
        }
    }

    // Page owns the new-project dialog.
    signal newProjectRequested()
}
