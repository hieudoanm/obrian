import QtQuick
import QtQuick.Layouts
import "../.."

// Channels tab — per-channel table with viewer-visibility toggles.
Card {
    Layout.fillWidth: true
    Layout.fillHeight: true

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 8
        RowLayout {
            Layout.fillWidth: true
            Text {
                text: recordingsDetail.channelRows.length + " channels · " + recordingsSignal.visibleChannelCount + " shown in viewer"
                color: theme.text_muted
                font.pixelSize: 12
            }
            Item { Layout.fillWidth: true }
            AppButton { text: "All"; kind: "ghost"; onClicked: recordingsSignal.setAllChannelsVisible(true) }
            AppButton { text: "None"; kind: "ghost"; onClicked: recordingsSignal.setAllChannelsVisible(false) }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 8
            color: theme.bg
            border.color: theme.line
            ListView {
                anchors.fill: parent
                anchors.margins: 6
                clip: true
                model: recordingsDetail.channelRows
                delegate: Rectangle {
                    width: ListView.view.width
                    height: 26
                    radius: 5
                    color: chMouse.containsMouse ? theme.hover : "transparent"
                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 8
                        spacing: 10
                        Rectangle {
                            width: 14; height: 14; radius: 3
                            Layout.alignment: Qt.AlignVCenter
                            color: modelData.visible ? theme.accent : "transparent"
                            border.color: modelData.visible ? theme.accent : theme.border
                            border.width: 1
                            Text {
                                visible: modelData.visible
                                anchors.centerIn: parent
                                text: "✓"
                                color: theme.on_accent
                                font.pixelSize: 10
                                font.weight: Font.Bold
                            }
                        }
                        Text {
                            text: modelData.name
                            color: modelData.bad ? theme.error : theme.text
                            font.pixelSize: 12
                            font.family: "monospace"
                            Layout.preferredWidth: 140
                            elide: Text.ElideRight
                        }
                        Text {
                            text: modelData.type
                            color: theme.text_muted
                            font.pixelSize: 11
                            Layout.preferredWidth: 110
                            elide: Text.ElideRight
                        }
                        Text {
                            text: modelData.unit
                            color: theme.text_muted
                            font.pixelSize: 11
                            Layout.preferredWidth: 60
                        }
                        Badge {
                            visible: modelData.bad
                            text: "bad"
                            kind: "error"
                        }
                        Text {
                            visible: modelData.hasPos
                            text: "◉"
                            color: theme.accent
                            font.pixelSize: 10
                        }
                        Text {
                            visible: !modelData.hasPos && modelData.type !== "—"
                            text: "no pos"
                            color: theme.text_muted
                            font.pixelSize: 10
                            opacity: 0.6
                        }
                    }
                    MouseArea {
                        id: chMouse
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: recordingsSignal.toggleChannelVisible(modelData.name)
                    }
                }
            }
        }
    }
}
