import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Saved benchmark runs — view into results, toggle compare, delete.
Card {
    id: card
    Layout.fillWidth: true
    Layout.preferredHeight: 190
    Layout.minimumHeight: 120

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 6

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Run history"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            Text {
                text: benchCtl.compareRows.length > 0
                      ? benchCtl.compareRows.length + " compared" : ""
                color: theme.accent
                font.pixelSize: 10
            }
            AppButton {
                text: "Clear"
                kind: "ghost"
                visible: benchCtl.compareRows.length > 0
                onClicked: benchCtl.clearCompareRuns()
            }
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 2
            model: benchCtl.runs

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: 34
                radius: 7
                color: modelData.id === (benchCtl.meta.run_id || "") ? theme.hover : "transparent"
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    spacing: 6
                    CheckBox {
                        checked: benchCtl.compareRows.some(function(r) { return r.run_id === modelData.id; })
                        onClicked: benchCtl.toggleCompareRun(modelData.id)
                        ToolTip.visible: hovered
                        ToolTip.text: "Include in comparison"
                    }
                    ColumnLayout {
                        spacing: 0
                        Layout.fillWidth: true
                        Text {
                            text: modelData.label
                            color: theme.text
                            font.pixelSize: 11
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: (modelData.recording_name || "") + " · "
                                  + modelData.n_models + " model(s) · " + modelData.status
                            color: theme.text_muted
                            font.pixelSize: 9
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                    AppButton {
                        text: "View"
                        kind: "ghost"
                        onClicked: benchCtl.viewRun(modelData.id)
                    }
                    Rectangle {
                        width: 18; height: 18; radius: 4
                        color: delArea.containsMouse
                               ? Qt.rgba(theme.error.r, theme.error.g, theme.error.b, 0.14)
                               : "transparent"
                        Text {
                            anchors.centerIn: parent
                            text: "×"
                            color: delArea.containsMouse ? theme.error : theme.text_muted
                            font.pixelSize: 10
                        }
                        MouseArea {
                            id: delArea
                            anchors.fill: parent
                            hoverEnabled: true
                            cursorShape: Qt.PointingHandCursor
                            onClicked: benchCtl.deleteRun(modelData.id)
                        }
                    }
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                iconName: "tasks"
                titleText: "No runs yet"
                messageText: "Completed benchmarks are saved here automatically."
            }
        }
    }
}
