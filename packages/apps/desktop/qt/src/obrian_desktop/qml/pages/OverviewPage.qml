import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"

Item {
    id: page


    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: col
            width: page.width - 48
            x: 24
            y: 24
            spacing: 20

            // Header
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    text: "Overview"
                    color: theme.text
                    font.pixelSize: 24
                    font.weight: Font.Bold
                    font.letterSpacing: -0.3
                }
                Text {
                    text: "OBrian runtime, library, and recent activity at a glance."
                    color: theme.text_secondary
                    font.pixelSize: 13
                }
            }

            // Metric cards — 3 → 2 → 1 columns, same breakpoints as card grids
            Grid {
                id: metricGrid
                Layout.fillWidth: true
                columns: page.width > 980 ? 3 : page.width > 620 ? 2 : 1
                columnSpacing: 16
                rowSpacing: 16
                Repeater {
                    model: [
                        { label: "Installed models", value: overviewCtl.installedCount, icon: "models" },
                        { label: "Library recordings", value: overviewCtl.recordingCount, icon: "recordings" },
                        { label: "Saved results", value: overviewCtl.resultCount, icon: "experiments" }
                    ]
                    delegate: Card {
                        width: (page.width - 48 - metricGrid.columnSpacing * (metricGrid.columns - 1)) / metricGrid.columns
                        height: 96
                        RowLayout {
                            anchors.fill: parent
                            anchors.margins: 18
                            spacing: 14
                            Rectangle {
                                Layout.preferredWidth: 40
                                Layout.preferredHeight: 40
                                radius: 9
                                color: Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.14)
                                Icon {
                                    anchors.centerIn: parent
                                    name: modelData.icon
                                    iconSize: 20
                                    color: theme.accent
                                }
                            }
                            Column {
                                Layout.alignment: Qt.AlignVCenter
                                spacing: 2
                                Text {
                                    text: modelData.value
                                    color: theme.text
                                    font.pixelSize: 22
                                    font.weight: Font.Bold
                                }
                                Text {
                                    text: modelData.label
                                    color: theme.text_muted
                                    font.pixelSize: 12
                                }
                            }
                        }
                    }
                }
            }

            // Device line
            Text {
                Layout.fillWidth: true
                visible: overviewCtl.device !== "unknown"
                text: "Active device: " + overviewCtl.device
                color: theme.text_muted
                font.pixelSize: 12
            }

            // Activity
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 10
                Text {
                    text: "Recent activity"
                    color: theme.text
                    font.pixelSize: 16
                    font.weight: Font.DemiBold
                }

                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: Math.min(actCol.implicitHeight + 24, 320)
                    visible: overviewCtl.activity.length > 0
                    clip: true
                    Column {
                        id: actCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.topMargin: 12
                        spacing: 0
                        Repeater {
                            model: overviewCtl.activity
                            delegate: Rectangle {
                                width: actCol.width
                                height: 40
                                color: modelData.alt ? theme.surface_alt : "transparent"
                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 16
                                    anchors.rightMargin: 16
                                    Text {
                                        text: modelData.text
                                        color: theme.text_secondary
                                        font.pixelSize: 13
                                        elide: Text.ElideRight
                                        Layout.fillWidth: true
                                    }
                                    Text {
                                        text: modelData.when
                                        color: theme.text_muted
                                        font.pixelSize: 12
                                    }
                                }
                            }
                        }
                    }
                }

                // Empty state
                Card {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 140
                    visible: overviewCtl.activity.length === 0
                    Column {
                        anchors.centerIn: parent
                        spacing: 8
                        Text {
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: "Nothing yet"
                            color: theme.text
                            font.pixelSize: 15
                            font.weight: Font.DemiBold
                        }
                        Text {
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: "Import a recording or install a model to get started."
                            color: theme.text_muted
                            font.pixelSize: 13
                        }
                        Row {
                            anchors.horizontalCenter: parent.horizontalCenter
                            spacing: 10
                            AppButton {
                                text: "Import recording"
                                iconName: "recordings"
                                onClicked: recordingsCtl.requestImport()
                            }
                            AppButton {
                                text: "Browse models"
                                iconName: "models"
                                kind: "ghost"
                                onClicked: app.navigate("models")
                            }
                        }
                    }
                }
            }

            Item { Layout.preferredHeight: 24 }
        }
    }
}
