import QtQuick
import QtQuick.Layouts
import QtQuick.Controls

// Centered empty-state block — drop inside a Card or any sized parent.
Item {
    id: root

    property string iconName: "models"
    property string titleText: ""
    property string messageText: ""
    property string actionText: ""
    property string actionIconName: ""
    property int iconSize: 44
    property int iconGlyph: 22

    signal actionClicked()

    implicitWidth: 320
    implicitHeight: col.implicitHeight

    Column {
        id: col
        anchors.centerIn: parent
        spacing: 10
        width: Math.min(360, root.width - 32)

        Rectangle {
            anchors.horizontalCenter: parent.horizontalCenter
            width: root.iconSize
            height: root.iconSize
            radius: width / 2
            color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.12)
            Icon {
                anchors.centerIn: parent
                name: root.iconName
                iconSize: root.iconGlyph
                color: theme.accent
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
            visible: root.actionText !== ""
            text: root.actionText
            iconName: root.actionIconName
            onClicked: root.actionClicked()
        }
    }
}
