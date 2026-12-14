import QtQuick
import QtQuick.Layouts

// Tab strip for the recording detail view.
Row {
    id: tabBar
    spacing: 4

    property string current: "overview"
    signal tabPicked(string key)

    Repeater {
        model: [
            { key: "overview", label: "Overview" },
            { key: "channels", label: "Channels" },
            { key: "signal", label: "Signal" },
            { key: "events", label: "Events & Annotations" },
            { key: "spatial", label: "Spatial" },
            { key: "metadata", label: "Metadata" },
            { key: "compare", label: "Compare" }
        ]
        delegate: Item {
            width: tabLabel.implicitWidth + 18
            height: 30
            Rectangle {
                anchors.fill: parent
                color: "transparent"
                Rectangle {
                    anchors.bottom: parent.bottom
                    width: parent.width
                    height: 2
                    color: tabBar.current === modelData.key ? theme.accent : "transparent"
                }
            }
            Text {
                id: tabLabel
                anchors.centerIn: parent
                text: modelData.label
                color: tabBar.current === modelData.key ? theme.text : theme.text_muted
                font.pixelSize: 13
                font.weight: tabBar.current === modelData.key ? Font.DemiBold : Font.Normal
            }
            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: tabBar.tabPicked(modelData.key)
            }
        }
    }
}
