import QtQuick
import QtQuick.Controls

// Primary action button with theme colors. kind: primary | ghost | danger
Button {
    id: root
    property string kind: "primary"
    property string iconName: ""

    padding: 8
    leftPadding: 14
    rightPadding: 14

    contentItem: Row {
        spacing: 7
        Icon {
            visible: root.iconName !== ""
            name: root.iconName
            iconSize: 15
            color: root.enabled ? root._fg : theme.text_muted
            anchors.verticalCenter: parent.verticalCenter
        }
        Text {
            text: root.text
            color: root.enabled ? root._fg : theme.text_muted
            font.pixelSize: 13
            font.weight: Font.DemiBold
            verticalAlignment: Text.AlignVCenter
        }
    }

    readonly property color _bg: {
        if (!root.enabled) return theme.surface_alt
        switch (root.kind) {
        case "primary": return root.hovered ? theme.accent_hover : theme.accent
        case "danger": return root.hovered ? Qt.lighter(theme.error, 1.15) : theme.error
        default: return root.hovered ? theme.hover : "transparent"
        }
    }
    readonly property color _fg: {
        if (root.kind === "ghost") return theme.text_secondary
        if (root.kind === "danger") return "#FFFFFF"
        return theme.on_accent
    }

    background: Rectangle {
        radius: height / 2
        color: root._bg
        border.color: root.kind === "ghost" ? theme.border : "transparent"
        border.width: root.kind === "ghost" ? 1 : 0
    }
}
