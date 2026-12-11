import QtQuick
import QtQuick.Layouts

// Status pill — kind: success | warning | error | accent | neutral
Rectangle {
    id: root
    property string text: ""
    property string kind: "neutral"
    property int padH: 10
    property int padV: 3

    readonly property color _bg: {
        switch (kind) {
        case "success": return theme.success
        case "warning": return theme.warning
        case "error": return theme.error
        case "accent": return theme.accent
        default: return theme.surface_alt
        }
    }
    readonly property color _fg: {
        switch (kind) {
        case "success": return Qt.darker(theme.success, 1.6)
        case "warning": return Qt.darker(theme.warning, 1.8)
        case "error": return Qt.darker(theme.error, 1.5)
        case "accent": return theme.on_accent
        default: return theme.text_secondary
        }
    }
    readonly property color _fill: kind === "accent" ? theme.accent
        : Qt.rgba(_bg.r, _bg.g, _bg.b, 0.16)

    implicitWidth: row.implicitWidth + padH * 2
    implicitHeight: row.implicitHeight + padV * 2
    radius: height / 2
    color: _fill

    Row {
        id: row
        anchors.centerIn: parent
        spacing: 4
        Text {
            text: root.text
            color: root._fg
            font.pixelSize: 11
            font.weight: Font.DemiBold
        }
    }
}
