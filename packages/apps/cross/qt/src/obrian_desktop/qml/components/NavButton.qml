import QtQuick
import QtQuick.Layouts
import QtQuick.Controls

// Sidebar nav entry — icon + label, active = accent pill. Collapses to icon-only.
Item {
    id: root
    property string navKey: ""
    property string iconName: ""
    property string label: ""
    property bool active: false
    property bool collapsed: false

    signal clicked()

    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: root.active ? Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.16)
            : area.containsMouse ? theme.hover : "transparent"
    }

    Row {
        anchors.verticalCenter: parent.verticalCenter
        anchors.left: parent.left
        anchors.leftMargin: root.collapsed ? (parent.width - 20) / 2 : 12
        spacing: 10
        Icon {
            name: root.iconName
            iconSize: 18
            color: root.active ? theme.accent : theme.text_secondary
        }
        Text {
            visible: !root.collapsed
            text: root.label
            color: root.active ? theme.accent : theme.text_secondary
            font.pixelSize: 13
            font.weight: root.active ? Font.DemiBold : Font.Normal
            anchors.verticalCenter: parent.verticalCenter
        }
    }

    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        cursorShape: Qt.PointingHandCursor
        onClicked: app.navigate(root.navKey)
        ToolTip.visible: containsMouse && root.collapsed
        ToolTip.text: root.label
        ToolTip.delay: 400
    }
}
