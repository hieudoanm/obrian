import QtQuick
import QtQuick.Layouts
import "../../components"

// Task center — live + recent background tasks with cancel/clear controls.
Card {
    id: card
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 300

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Background tasks"
                color: theme.text
                font.pixelSize: 15
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            Text {
                text: tasksCtl.runningCount + " running"
                color: tasksCtl.busy ? theme.accent : theme.text_muted
                font.pixelSize: 11
            }
            AppButton {
                text: "Clear history"
                kind: "ghost"
                enabled: tasksCtl.tasks.length > 0
                onClicked: tasksCtl.clearHistory()
            }
        }
        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 4
            model: tasksCtl.tasks

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: rowCol.implicitHeight + 14
                radius: 8
                color: theme.surface_alt
                border.color: theme.border

                RowLayout {
                    id: rowCol
                    anchors.fill: parent
                    anchors.margins: 10
                    spacing: 10

                    Rectangle {
                        width: 9; height: 9; radius: 5
                        color: modelData.status === "running" ? theme.accent
                               : modelData.status === "succeeded" ? theme.success
                               : modelData.status === "failed" ? theme.error
                               : modelData.status === "cancelling" ? theme.warning
                               : theme.text_muted
                        Layout.alignment: Qt.AlignVCenter
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 2
                        Text {
                            text: modelData.name || ("task " + modelData.id)
                            color: theme.text
                            font.pixelSize: 12
                            font.weight: Font.Medium
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            visible: (modelData.message || "") !== ""
                            text: modelData.message || ""
                            color: theme.text_muted
                            font.pixelSize: 10
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                    // Progress bar for active tasks
                    Rectangle {
                        visible: modelData.status === "running" || modelData.status === "cancelling"
                        width: 80; height: 5; radius: 3
                        color: theme.hover
                        Rectangle {
                            width: parent.width * (modelData.progress || 0)
                            height: parent.height
                            radius: 3
                            color: theme.accent
                        }
                    }
                    Text {
                        text: modelData.elapsed || ""
                        color: theme.text_muted
                        font.pixelSize: 10
                        Layout.preferredWidth: 52
                        horizontalAlignment: Text.AlignRight
                    }
                    Text {
                        text: modelData.status
                        color: theme.text_secondary
                        font.pixelSize: 10
                        Layout.preferredWidth: 72
                    }
                    AppButton {
                        visible: modelData.status === "queued" || modelData.status === "running" || modelData.status === "cancelling"
                        text: "Cancel"
                        kind: "ghost"
                        enabled: modelData.status !== "cancelling"
                        onClicked: tasksCtl.cancelTask(modelData.id)
                    }
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "tasks"
                titleText: "No tasks"
                messageText: "Background work — imports, scans, runs, benchmarks — appears here."
            }
        }
    }
}
