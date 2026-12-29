import QtQuick
import QtQuick.Controls

// Themed combo box for filter/sort pickers.
// `model` = display labels (string list); `optionValues` = parallel raw
// values (optional — falls back to the label itself).
// Emits `chosen(value)` on activation.
ComboBox {
    id: root
    property var optionValues: []
    signal chosen(var value)

    implicitHeight: 32
    implicitWidth: 150

    onActivated: function(index) {
        var v = (root.optionValues.length === root.model.length && root.model.length > 0)
            ? root.optionValues[index] : root.currentText
        root.chosen(v)
    }

    contentItem: Text {
        text: parent.displayText
        color: theme.text
        font.pixelSize: 12
        verticalAlignment: Text.AlignVCenter
        leftPadding: 10
        elide: Text.ElideRight
    }
    indicator: Text {
        text: "▾"
        color: theme.text_muted
        font.pixelSize: 11
        anchors.right: parent.right
        anchors.rightMargin: 10
        anchors.verticalCenter: parent.verticalCenter
    }
    background: Rectangle {
        radius: 7
        color: theme.bg
        border.color: theme.border
    }
    popup: Popup {
        y: parent.height
        width: Math.max(parent.width, 170)
        implicitHeight: Math.min(contentHeight + 8, 300)
        padding: 4
        background: Rectangle {
            radius: 8
            color: theme.surface
            border.color: theme.border
        }
        contentItem: ListView {
            id: popupList
            clip: true
            model: root.model
            currentIndex: root.highlightedIndex
            ScrollIndicator.vertical: ScrollIndicator {}
            delegate: ItemDelegate {
                required property int index
                required property string modelData
                width: popupList.width
                highlighted: index === root.highlightedIndex
                contentItem: Text {
                    text: modelData
                    color: theme.text
                    font.pixelSize: 12
                    verticalAlignment: Text.AlignVCenter
                    leftPadding: 8
                }
                background: Rectangle {
                    radius: 5
                    color: parent.highlighted ? theme.hover : "transparent"
                }
            }
        }
    }
}
