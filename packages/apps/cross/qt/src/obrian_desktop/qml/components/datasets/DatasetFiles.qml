import QtQuick
import QtQuick.Layouts
import "../../components"

// File inventory for the selected dataset — click a row to open it.
Card {
    id: card
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 160

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        Text {
            text: "Files (" + datasetsCtl.files.length + ")"
            color: theme.text
            font.pixelSize: 13
            font.weight: Font.Bold
        }
        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 1
            model: datasetsCtl.files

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
                    Text {
                        text: modelData.name
                        color: theme.text
                        font.pixelSize: 11
                        elide: Text.ElideMiddle
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.rel
                        color: theme.text_muted
                        font.pixelSize: 10
                        elide: Text.ElideMiddle
                        Layout.preferredWidth: 180
                        visible: card.width > 700
                    }
                    Rectangle {
                        radius: 7
                        color: modelData.kind === "volume"
                               ? Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.14)
                               : Qt.rgba(theme.text_muted.r, theme.text_muted.g, theme.text_muted.b, 0.14)
                        implicitWidth: kindText.implicitWidth + 10
                        implicitHeight: 15
                        Text {
                            id: kindText
                            anchors.centerIn: parent
                            text: modelData.kind === "volume" ? "NIfTI" : modelData.modality
                            color: modelData.kind === "volume" ? theme.accent : theme.text_secondary
                            font.pixelSize: 9
                        }
                    }
                }
                MouseArea {
                    id: rowArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: datasetsCtl.openFile(modelData.path)
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "datasets"
                titleText: "No openable files"
                messageText: "This folder has no supported signal (.fif/.edf/…) or NIfTI (.nii) files."
            }
        }
    }
}
