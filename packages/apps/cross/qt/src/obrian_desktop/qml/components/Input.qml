import QtQuick
import QtQuick.Controls

// Styled text input bound to the theme palette.
TextField {
    id: root

    color: theme.text
    font.pixelSize: 13
    leftPadding: 10
    rightPadding: 10
    topPadding: 6
    bottomPadding: 6

    background: Rectangle {
        radius: 7
        color: theme.bg
        border.color: root.activeFocus ? theme.accent : theme.border
        border.width: 1
    }
}
