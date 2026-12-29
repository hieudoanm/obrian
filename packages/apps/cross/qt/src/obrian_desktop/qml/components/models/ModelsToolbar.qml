import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import ".."

// Sort tabs + result count + debounced search for the Models browse view.
RowLayout {
    id: root
    property string sortKey: "name"

    Layout.fillWidth: true
    spacing: 8

    Row {
        spacing: 2
        Repeater {
            model: [
                { key: "name", label: "Name" },
                { key: "params", label: "Params" }
            ]
            delegate: Item {
                width: tabLabel.implicitWidth + 20
                height: 30
                Rectangle {
                    anchors.fill: parent
                    color: "transparent"
                    Rectangle {
                        anchors.bottom: parent.bottom
                        width: parent.width
                        height: 2
                        color: root.sortKey === modelData.key ? theme.accent : "transparent"
                    }
                }
                Text {
                    id: tabLabel
                    anchors.centerIn: parent
                    text: modelData.label
                    color: root.sortKey === modelData.key ? theme.text : theme.text_muted
                    font.pixelSize: 13
                    font.weight: root.sortKey === modelData.key ? Font.DemiBold : Font.Normal
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        root.sortKey = modelData.key
                        modelsCtl.setSort(modelData.key)
                    }
                }
            }
        }
    }
    Text {
        text: modelsCtl.countText
        color: theme.text_muted
        font.pixelSize: 12
    }
    Item { Layout.fillWidth: true }
    Input {
        id: searchInput
        Layout.fillWidth: true
        Layout.minimumWidth: 200
        placeholderText: "Search models…"
        onTextChanged: searchDebounce.restart()
        Timer {
            id: searchDebounce
            interval: 250
            onTriggered: modelsCtl.setSearchText(searchInput.text)
        }
    }
}
