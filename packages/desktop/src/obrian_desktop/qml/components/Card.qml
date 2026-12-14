import QtQuick

// Rounded surface card — defined by a 1px theme.line border (light theme
// surfaces match the page bg, so the border carries the separation).
Rectangle {
    id: root
    property color fillColor: theme.surface
    property bool bordered: true
    radius: 10
    color: fillColor
    border.color: theme.line
    border.width: bordered ? 1 : 0
}
