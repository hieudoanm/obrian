import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import "../components/tasks"

Item {
    id: page

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 16

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            Text {
                text: "Task Center"
                color: theme.text
                font.pixelSize: 24
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }
            Text {
                text: "Every background job in the app — status, progress, elapsed time and cooperative cancellation. History persists across restarts."
                color: theme.text_secondary
                font.pixelSize: 13
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }

        TaskList { Layout.fillWidth: true; Layout.fillHeight: true }
    }
}
