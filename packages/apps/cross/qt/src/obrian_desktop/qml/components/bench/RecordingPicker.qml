import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Recording multi-select — checkboxes feed benchCtl.toggleRecording.
Card {
    id: card
    Layout.fillWidth: true
    implicitHeight: col.implicitHeight + 24

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Recordings"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            Text {
                text: benchCtl.selectedCount + " selected"
                color: theme.text_muted
                font.pixelSize: 10
            }
            AppButton { text: "All"; kind: "ghost"; onClicked: benchCtl.selectAllRecordings() }
            AppButton { text: "None"; kind: "ghost"; onClicked: benchCtl.clearRecordings() }
        }

        ListView {
            Layout.fillWidth: true
            Layout.preferredHeight: Math.min(160, count * 30 + 8)
            clip: true
            spacing: 2
            model: benchCtl.recordings

            delegate: Rectangle {
                width: ListView.view.width
                height: 30
                radius: 7
                color: modelData.selected ? theme.hover : "transparent"
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    spacing: 8
                    CheckBox {
                        checked: modelData.selected
                        onClicked: benchCtl.toggleRecording(modelData.id)
                    }
                    Text {
                        text: modelData.name
                        color: theme.text
                        font.pixelSize: 12
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        visible: modelData.modality !== ""
                        text: modelData.modality
                        color: theme.text_muted
                        font.pixelSize: 10
                    }
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "recordings"
                titleText: "No recordings"
                messageText: "Import recordings first — benchmarks run on library files."
            }
        }
    }
}
