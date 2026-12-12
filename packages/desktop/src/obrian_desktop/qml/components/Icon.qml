import QtQuick
import Qt5Compat.GraphicalEffects

// Tinted SVG icon — glyphs are single-color fills, recolored via ColorOverlay.
// `iconBase` is a context property ("file:///…/resources/icons/").
Item {
    id: root
    property string name: ""
    property color color: "white"
    property int iconSize: 18

    implicitWidth: iconSize
    implicitHeight: iconSize

    Image {
        anchors.fill: parent
        source: root.name !== "" ? iconBase + root.name + ".svg" : ""
        sourceSize.width: root.iconSize * 2
        sourceSize.height: root.iconSize * 2
        fillMode: Image.PreserveAspectFit
        layer.enabled: true
        layer.effect: ColorOverlay { color: root.color }
    }
}
