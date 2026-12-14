import QtQuick
import QtQuick.Layouts
import QtQuick.Controls

// Filter chip — pill toggle. checked = accent fill.
Button {
    id: root
    property string chipText: ""
    checkable: true
    autoExclusive: false

    padding: 6
    leftPadding: 12
    rightPadding: 12

    contentItem: Text {
        text: root.chipText
        color: root.checked ? theme.on_accent : theme.text_secondary
        font.pixelSize: 12
        font.weight: Font.DemiBold
        horizontalAlignment: Text.AlignHCenter
        verticalAlignment: Text.AlignVCenter
    }

    background: Rectangle {
        radius: height / 2
        color: root.checked ? theme.accent
            : root.hovered ? theme.hover : theme.surface_alt
        border.color: "transparent"
    }
}
