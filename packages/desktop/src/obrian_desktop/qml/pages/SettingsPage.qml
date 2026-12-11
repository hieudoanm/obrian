import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../components"
import Qt.labs.platform

Item {
    id: page

    Flickable {
        anchors.fill: parent
        contentHeight: col.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: col
            width: Math.min(page.width - 48, 640)
            x: (page.width - width) / 2
            y: 24
            spacing: 20

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text {
                    text: "Settings"
                    color: theme.text
                    font.pixelSize: 24
                    font.weight: Font.Bold
                    font.letterSpacing: -0.3
                }
                Text {
                    text: "Application preferences."
                    color: theme.text_secondary
                    font.pixelSize: 13
                }
            }

            SectionTitle { sectionText: "General" }
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: themeRow.implicitHeight + 24
                RowLayout {
                    id: themeRow
                    anchors.fill: parent
                    anchors.margins: 14
                    spacing: 16
                    Text { text: "Theme"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
                    ComboBox {
                        Layout.fillWidth: true
                        model: ["light", "system", "dark"]
                        currentIndex: Math.max(0, ["light", "system", "dark"].indexOf(settingsCtl.theme))
                        onActivated: function(index) { settingsCtl.setTheme(currentText) }
                        contentItem: Text {
                            text: parent.displayText
                            color: theme.text
                            font.pixelSize: 13
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 10
                        }
                        background: Rectangle {
                            radius: 7
                            color: theme.bg
                            border.color: theme.border
                        }
                    }
                }
            }

            SectionTitle { sectionText: "Runtime" }
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: runtimeCol.implicitHeight + 24
                ColumnLayout {
                    id: runtimeCol
                    anchors.fill: parent
                    anchors.margins: 14
                    spacing: 12
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        Text { text: "Default device"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
                        ComboBox {
                            Layout.fillWidth: true
                            model: ["auto", "cpu", "mps", "cuda"]
                            currentIndex: Math.max(0, ["auto", "cpu", "mps", "cuda"].indexOf(settingsCtl.device))
                            onActivated: function(index) { settingsCtl.setDevice(currentText) }
                            contentItem: Text {
                                text: parent.displayText
                                color: theme.text
                                font.pixelSize: 13
                                verticalAlignment: Text.AlignVCenter
                                leftPadding: 10
                            }
                            background: Rectangle {
                                radius: 7
                                color: theme.bg
                                border.color: theme.border
                            }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        Text { text: "Models directory"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
                        Text {
                            Layout.fillWidth: true
                            text: settingsCtl.modelsDir
                            color: theme.text_muted
                            font.pixelSize: 12
                            font.family: "monospace"
                            elide: Text.ElideMiddle
                        }
                    }
                }
            }

            SectionTitle { sectionText: "Storage" }
            Card {
                Layout.fillWidth: true
                Layout.preferredHeight: storageCol.implicitHeight + 24
                ColumnLayout {
                    id: storageCol
                    anchors.fill: parent
                    anchors.margins: 14
                    spacing: 12
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 5
                        Text { text: "Output directory"; color: theme.text; font.pixelSize: 13 }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            Input {
                                id: outInput
                                Layout.fillWidth: true
                                text: settingsCtl.outputDir
                                placeholderText: "(default: obrian results dir)"
                                onTextChanged: settingsCtl.setOutputDir(text)
                            }
                            AppButton {
                                text: "…"
                                kind: "ghost"
                                onClicked: outDirDialog.open()
                            }
                        }
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        Text { text: "Results directory"; color: theme.text; font.pixelSize: 13; Layout.preferredWidth: 160 }
                        Text {
                            Layout.fillWidth: true
                            text: settingsCtl.resultsDir
                            color: theme.text_muted
                            font.pixelSize: 12
                            font.family: "monospace"
                            elide: Text.ElideMiddle
                        }
                    }
                }
            }

            SectionTitle { sectionText: "About" }
            Card {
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

            Item { Layout.fillHeight: true }

            RowLayout {
                Layout.fillWidth: true
                AppButton {
                    text: "Save"
                    onClicked: settingsCtl.save()
                }
            }

            Item { Layout.preferredHeight: 24 }
        }
    }

    FolderDialog {
        id: outDirDialog
        title: "Output directory"
        onAccepted: settingsCtl.setOutputDir(selectedFolder)
    }

    component SectionTitle: Text {
        property string sectionText: ""
        text: sectionText
        color: theme.text
        font.pixelSize: 16
        font.weight: Font.DemiBold
        topPadding: 4
    }
}
