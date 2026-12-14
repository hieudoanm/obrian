import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Pick a library item (recording / dataset / benchmark run) to add to the project.
Dialog {
    id: dlg
    modal: true
    anchors.centerIn: parent
    width: 460
    height: 420
    padding: 0
    title: ""

    background: Rectangle {
        radius: 10
        color: theme.surface
        border.color: theme.border
    }

    onOpened: projectsCtl.setPickerKind("recording")

    contentItem: ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10

        Text {
            text: "Add item to project"
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.DemiBold
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Repeater {
                model: ["recording", "dataset", "benchmark_run"]
                delegate: AppButton {
                    required property var modelData
                    text: ({ "recording": "Recordings", "dataset": "Datasets",
                             "benchmark_run": "Bench runs" })[modelData]
                    kind: projectsCtl.pickerKind === modelData ? "primary" : "ghost"
                    onClicked: projectsCtl.setPickerKind(modelData)
                }
            }
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 2
            model: projectsCtl.pickerItems

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: 40
                radius: 7
                color: modelData.added ? "transparent" : (hoverArea.containsMouse ? theme.hover : "transparent")
                opacity: modelData.added ? 0.45 : 1.0

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 8
                    spacing: 8
                    Icon {
                        name: ({ "recording": "recordings", "dataset": "datasets",
                                 "benchmark_run": "experiments" })[projectsCtl.pickerKind]
                        iconSize: 15
                        color: theme.text_secondary
                    }
                    ColumnLayout {
                        spacing: 0
                        Layout.fillWidth: true
                        Text {
                            text: modelData.name
                            color: theme.text
                            font.pixelSize: 12
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.detail
                            color: theme.text_muted
                            font.pixelSize: 10
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                    AppButton {
                        text: modelData.added ? "Added" : "Add"
                        kind: modelData.added ? "ghost" : "primary"
                        enabled: !modelData.added
                        onClicked: projectsCtl.addItem(projectsCtl.pickerKind, modelData.id)
                    }
                }
                MouseArea {
                    id: hoverArea
                    anchors.fill: parent
                    hoverEnabled: true
                    enabled: !modelData.added
                }
            }

            EmptyState {
                anchors.centerIn: parent
                visible: projectsCtl.pickerItems.length === 0
                iconName: "recordings"
                titleText: "Nothing to add"
                messageText: "The library has no items of this kind yet."
            }
        }

        RowLayout {
            Layout.fillWidth: true
            AppButton {
                text: "Close"
                kind: "ghost"
                Layout.fillWidth: true
                onClicked: dlg.close()
            }
        }
    }
}
