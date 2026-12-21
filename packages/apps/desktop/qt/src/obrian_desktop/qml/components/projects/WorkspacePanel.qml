import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Workspace — associated items with per-item notes, open/remove actions.
Card {
    id: card
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 200
    visible: projectsCtl.hasSelection

    function kindIcon(k) {
        return ({ "recording": "recordings", "dataset": "datasets",
                  "benchmark_run": "experiments" })[k] || "recordings"
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Workspace — " + projectsCtl.itemCount + " items"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            RowLayout {
                spacing: 4
                AppButton {
                    text: "→ Bench"
                    kind: "ghost"
                    enabled: projectsCtl.workspace.some(function(i) { return i.kind === "recording" && i.exists; })
                    onClicked: projectsCtl.handoff("bench")
                    ToolTip.visible: hovered
                    ToolTip.text: "Send project recordings to Benchmark Lab"
                }
                AppButton {
                    text: "→ Batch"
                    kind: "ghost"
                    enabled: projectsCtl.workspace.some(function(i) { return i.kind === "recording" && i.exists; })
                    onClicked: projectsCtl.handoff("experiments")
                    ToolTip.visible: hovered
                    ToolTip.text: "Send project recordings to batch Experiments"
                }
                AppButton {
                    text: "Add item"
                    kind: "ghost"
                    iconName: "recordings"
                    onClicked: card.addRequested()
                }
            }
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 4
            model: projectsCtl.workspace

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: 58
                radius: 7
                color: theme.surface_alt
                border.color: modelData.exists ? "transparent" : theme.error
                border.width: modelData.exists ? 0 : 1

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 10
                    anchors.rightMargin: 6
                    spacing: 8

                    Icon {
                        name: card.kindIcon(modelData.kind)
                        iconSize: 16
                        color: modelData.exists ? theme.text_secondary : theme.error
                    }
                    ColumnLayout {
                        spacing: 1
                        Layout.fillWidth: true
                        Text {
                            text: modelData.name
                            color: modelData.exists ? theme.text : theme.error
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.exists ? modelData.subtitle
                                  : modelData.subtitle + " — missing"
                            color: theme.text_muted
                            font.pixelSize: 10
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Input {
                            Layout.fillWidth: true
                            placeholderText: "Note for this item…"
                            font.pixelSize: 10
                            padding: 4
                            text: modelData.note || ""
                            onEditingFinished: projectsCtl.setItemNote(modelData.id, text)
                        }
                    }
                    Column {
                        spacing: 2
                        AppButton {
                            text: "Open"
                            kind: "ghost"
                            enabled: modelData.exists
                            onClicked: projectsCtl.openItem(modelData.kind, modelData.ref_id)
                        }
                        AppButton {
                            text: "Remove"
                            kind: "ghost"
                            onClicked: projectsCtl.removeItem(modelData.id)
                        }
                    }
                }
            }

            EmptyState {
                anchors.centerIn: parent
                visible: projectsCtl.workspace.length === 0
                iconName: "recordings"
                titleText: "Workspace is empty"
                messageText: "Add recordings, datasets or benchmark runs to this project."
            }
        }
    }

    signal addRequested()
}
