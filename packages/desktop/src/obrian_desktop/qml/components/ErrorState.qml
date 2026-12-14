import QtQuick
import QtQuick.Layouts
import QtQuick.Controls

// Centered error-state block with a retry action.
Item {
    id: root

    property string titleText: "Something went wrong"
    property string messageText: ""
    property string actionText: "Retry"

    signal actionClicked()

    implicitWidth: 320
    implicitHeight: col.implicitHeight

    Column {
        id: col
        anchors.centerIn: parent
        spacing: 10
        width: Math.min(400, root.width - 32)

        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            width: 44
            height: 44
            radius: 22
            color: Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.14)
            Icon {
                anchors.centerIn: parent
                name: "error"
                iconSize: 22
                color: theme.error
            }
        }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: root.titleText
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.DemiBold
            wrapMode: Text.WordWrap
        }
        Text {
            anchors.horizontalCenter: parent.horizontalCenter
            width: parent.width
            horizontalAlignment: Text.AlignHCenter
            text: root.messageText
            color: theme.text_muted
            font.pixelSize: 13
            wrapMode: Text.WordWrap
            visible: root.messageText !== ""
        }
        AppButton {
            anchors.horizontalCenter: parent.horizontalCenter
            text: root.actionText
            iconName: ""
            onClicked: root.actionClicked()
        }
    }
}
