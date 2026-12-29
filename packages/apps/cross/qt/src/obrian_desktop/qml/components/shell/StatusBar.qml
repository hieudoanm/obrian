import QtQuick
import QtQuick.Layouts
import QtQuick.Controls

// Status bar — transient controller status messages.
Rectangle {
    Layout.fillWidth: true
    Layout.preferredHeight: 30
    color: theme.sidebar_bg
    Rectangle {
        anchors.top: parent.top
        width: parent.width
        height: 1
        color: theme.line
    }
    Row {
        anchors.verticalCenter: parent.verticalCenter
        anchors.left: parent.left
        anchors.leftMargin: 16
        spacing: 10
        Text {
            text: app.statusMessage
            color: theme.text_muted
            font.pixelSize: 12
        }
        Text {
            visible: tasksCtl.runningCount > 0
            text: tasksCtl.runningCount + (tasksCtl.runningCount === 1 ? " task running" : " tasks running")
            color: theme.accent
            font.pixelSize: 12
        }
    }
}
