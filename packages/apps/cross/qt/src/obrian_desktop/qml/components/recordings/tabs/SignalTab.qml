import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../.."

// Signal tab — channel rail + transport controls + canvas viewer.
Card {
    Layout.fillWidth: true
    Layout.fillHeight: true

    RowLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10

        // channel toggle rail
        Rectangle {
            Layout.preferredWidth: 170
            Layout.fillHeight: true
            radius: 8
            color: theme.bg
            border.color: theme.line
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 8
                spacing: 6
                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        text: "Channels (" + recordingsSignal.visibleChannelCount + ")"
                        color: theme.text_muted
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    AppButton { text: "All"; kind: "ghost"; onClicked: recordingsSignal.setAllChannelsVisible(true) }
                }
                Flickable {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    contentHeight: chRailCol.implicitHeight
                    clip: true
                    Column {
                        id: chRailCol
                        width: parent.width
                        spacing: 2
                        Repeater {
                            model: recordingsDetail.channelRows
                            delegate: Rectangle {
                                width: chRailCol.width
                                height: 22
                                radius: 4
                                color: railMouse.containsMouse ? theme.hover : "transparent"
                                Row {
                                    anchors.fill: parent
                                    anchors.leftMargin: 6
                                    spacing: 6
                                    Rectangle {
                                        width: 11; height: 11; radius: 2
                                        anchors.verticalCenter: parent.verticalCenter
                                        color: modelData.visible ? theme.accent : "transparent"
                                        border.color: modelData.visible ? theme.accent : theme.border
                                    }
                                    Text {
                                        anchors.verticalCenter: parent.verticalCenter
                                        text: modelData.name
                                        color: modelData.visible ? theme.text : theme.text_muted
                                        font.pixelSize: 11
                                        font.family: "monospace"
                                        elide: Text.ElideRight
                                        width: parent.width - 60
                                    }
                                }
                                MouseArea {
                                    id: railMouse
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
        }

        // viewer
        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                AppButton { text: "⏮ Start"; kind: "ghost"; onClicked: recordingsSignal.viewerReset() }
                AppButton { text: "◀"; kind: "ghost"; onClicked: recordingsSignal.viewerPan(-1) }
                AppButton { text: "▶"; kind: "ghost"; onClicked: recordingsSignal.viewerPan(1) }
                AppButton { text: "−"; kind: "ghost"; onClicked: recordingsSignal.viewerZoom(0.67) }
                AppButton { text: "+"; kind: "ghost"; onClicked: recordingsSignal.viewerZoom(1.5) }
                Text {
                    text: recordingsSignal.viewerWindowText
                    color: theme.text_muted
                    font.pixelSize: 11
                    font.family: "monospace"
                }
                Item { Layout.fillWidth: true }
                CheckBox {
                    id: normCheck
                    text: "Normalise"
                    checked: recordingsSignal.viewerNormalize
                    onToggled: recordingsSignal.setViewerNormalize(checked)
                    contentItem: Text {
                        text: normCheck.text
                        color: theme.text_secondary
                        font.pixelSize: 12
                    }
                    indicator: Rectangle {
                        width: 14; height: 14; radius: 3
                        anchors.verticalCenter: parent.verticalCenter
                        color: normCheck.checked ? theme.accent : "transparent"
                        border.color: normCheck.checked ? theme.accent : theme.border
                    }
                }
                AppButton {
                    text: "Save window…"
                    kind: "ghost"
                    enabled: recordingsSignal.viewerHasData
                    onClicked: recordingsDerive.requestDerive()
                }
            }

            SignalCanvas {
                Layout.fillWidth: true
                Layout.fillHeight: true
            }
        }
    }
}
