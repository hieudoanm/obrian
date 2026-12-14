import QtQuick
import QtQuick.Layouts
import "../../components"

// Installed-model checklist — toggle models to include in the run.
Card {
    id: card
    Layout.preferredWidth: 300
    Layout.fillHeight: true
    Layout.minimumHeight: 200

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Models (" + benchCtl.models.length + ")"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            AppButton { text: "All"; kind: "ghost"; onClicked: benchCtl.selectAllModels() }
            AppButton { text: "None"; kind: "ghost"; onClicked: benchCtl.clearModels() }
        }
        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 1
            model: benchCtl.models

            delegate: Rectangle {
                width: ListView.view.width
                height: 30
                radius: 6
                color: rowArea.containsMouse ? theme.hover : "transparent"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    spacing: 8
                    Rectangle {
                        width: 14; height: 14; radius: 4
                        color: modelData.selected ? theme.accent : "transparent"
                        border.color: modelData.selected ? theme.accent : theme.border
                        border.width: 1
                        Text {
                            anchors.centerIn: parent
                            visible: modelData.selected
                            text: "✓"
                            color: theme.on_accent
                            font.pixelSize: 9
                            font.weight: Font.Bold
                        }
                    }
                    Text {
                        text: modelData.name
                        color: theme.text
                        font.pixelSize: 11
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.version
                        color: theme.text_muted
                        font.pixelSize: 9
                    }
                }
                MouseArea {
                    id: rowArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: benchCtl.toggleModel(modelData.id)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "models"
                titleText: "No installed models"
                messageText: "Install models on the Models page first — only installed models can be benchmarked."
            }
        }
    }
}
