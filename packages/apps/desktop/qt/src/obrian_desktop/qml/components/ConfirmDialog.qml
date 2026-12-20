import QtQuick
import QtQuick.Controls

// Themed confirm dialog — danger action.
Dialog {
    id: root
    property string dialogTitle: ""
    property string itemName: ""
    property string message: ""
    property string dangerText: "Confirm"
    signal confirmed()

    modal: true
    anchors.centerIn: parent
    standardButtons: Dialog.NoButton

    background: Rectangle {
        radius: 10
        color: theme.surface
        border.color: theme.border
    }
    header: Text {
        text: root.dialogTitle
        color: theme.text
        font.pixelSize: 15
        font.weight: Font.DemiBold
        padding: 16
    }
    contentItem: Column {
        spacing: 18
        Text {
            text: root.message
            color: theme.text_secondary
            font.pixelSize: 13
            wrapMode: Text.WordWrap
            width: 380
        }
        Row {
            anchors.right: parent.right
            spacing: 8
            Button {
                text: "Cancel"
                onClicked: root.close()
                contentItem: Text {
                    text: parent.text
                    color: theme.text_secondary
                    font.pixelSize: 13
                    horizontalAlignment: Text.AlignHCenter
                }
                background: Rectangle {
                    radius: height / 2
                    color: parent.hovered ? theme.hover : "transparent"
                    border.color: theme.border
                }
            }
            Button {
                text: root.dangerText
                onClicked: { root.confirmed(); root.close() }
                contentItem: Text {
                    text: parent.text
                    color: "#FFFFFF"
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                    horizontalAlignment: Text.AlignHCenter
                }
                background: Rectangle {
                    radius: height / 2
                    color: parent.hovered ? Qt.lighter(theme.error, 1.15) : theme.error
                }
            }
        }
    }
}
