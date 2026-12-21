import QtQuick
import QtQuick.Layouts
import ".."

// About section: version/runtime rows + documentation links.
Card {
    id: root
    Layout.fillWidth: true
    Layout.preferredHeight: aboutCol.implicitHeight + 24

    ColumnLayout {
        id: aboutCol
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8
        Repeater {
            model: settingsCtl.aboutRows
            delegate: RowLayout {
                Layout.fillWidth: true
                spacing: 16
                Text { text: modelData.key; color: theme.text_secondary; font.pixelSize: 13; Layout.fillWidth: true }
                Text { text: modelData.value; color: theme.text; font.pixelSize: 12; font.family: "monospace" }
            }
        }
        Row {
            spacing: 18
            Text {
                text: "Documentation"
                color: theme.accent
                font.pixelSize: 12
                font.underline: linksArea.containsMouse
                anchors.verticalCenter: parent.verticalCenter
                MouseArea {
                    id: linksArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: Qt.openUrlExternally("https://hieudoanm.github.io/obrian/")
                }
            }
            Text {
                text: "GitHub"
                color: theme.accent
                font.pixelSize: 12
                font.underline: ghArea.containsMouse
                anchors.verticalCenter: parent.verticalCenter
                MouseArea {
                    id: ghArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: Qt.openUrlExternally("https://github.com/hieudoanm/obrian")
                }
            }
        }
    }
}
