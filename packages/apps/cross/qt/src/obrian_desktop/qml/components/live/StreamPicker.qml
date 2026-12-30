import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Stream scan + session configuration card.
Card {
    id: card
    Layout.preferredWidth: 300
    Layout.fillHeight: true
    Layout.minimumHeight: 200

    property string selectedStream: ""
    property string selectedModel: ""

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "LSL streams"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
                Layout.fillWidth: true
            }
            AppButton {
                text: liveCtl.scanning ? "Scanning…" : "Scan"
                kind: "ghost"
                enabled: !liveCtl.scanning && !liveCtl.active
                onClicked: liveCtl.scan()
            }
        }
        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        ListView {
            id: streamListView
            Layout.fillWidth: true
            Layout.preferredHeight: 140
            clip: true
            spacing: 1
            model: liveCtl.streamList

            delegate: Rectangle {
                required property var modelData
                width: ListView.view.width
                height: 42
                radius: 6
                color: card.selectedStream === modelData.name ? theme.selection
                       : rowArea.containsMouse ? theme.hover : "transparent"

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 6
                    spacing: 1
                    Text {
                        text: modelData.name
                        color: theme.text
                        font.pixelSize: 11
                        font.weight: Font.Medium
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.type + " · " + modelData.channels + " ch · "
                              + (modelData.srate > 0 ? modelData.srate + " Hz" : "irregular")
                        color: theme.text_muted
                        font.pixelSize: 9
                    }
                }
                MouseArea {
                    id: rowArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    enabled: !liveCtl.active
                    onClicked: card.selectedStream = modelData.name
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                visible: liveCtl.streamList.length === 0 && !liveCtl.scanning
                iconName: "recordings"
                titleText: "No streams found"
                messageText: "Start an LSL outlet on this network, then scan."
            }
        }

        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        Text {
            text: "Model"
            color: theme.text_secondary
            font.pixelSize: 11
        }
        OptionCombo {
            id: modelCombo
            Layout.fillWidth: true
            model: liveCtl.modelList.map(function (m) { return m.id })
            enabled: !liveCtl.active
            onCurrentTextChanged: card.selectedModel = currentText
            Component.onCompleted: card.selectedModel = currentText
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Window (s)"; color: theme.text_secondary; font.pixelSize: 10 }
                Input {
                    id: windowInput
                    Layout.fillWidth: true
                    text: "4.0"
                    enabled: !liveCtl.active
                    validator: DoubleValidator { bottom: 0.1; top: 120.0 }
                }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text { text: "Step (s)"; color: theme.text_secondary; font.pixelSize: 10 }
                Input {
                    id: stepInput
                    Layout.fillWidth: true
                    text: "2.0"
                    enabled: !liveCtl.active
                    validator: DoubleValidator { bottom: 0.1; top: 120.0 }
                }
            }
        }

        Item { Layout.fillHeight: true }

        Text {
            visible: liveCtl.error.length > 0
            text: liveCtl.error
            color: theme.error
            font.pixelSize: 10
            wrapMode: Text.Wrap
            Layout.fillWidth: true
        }

        AppButton {
            Layout.fillWidth: true
            text: liveCtl.active ? "Stop" : "Start streaming"
            kind: liveCtl.active ? "danger" : "primary"
            enabled: liveCtl.active
                     || (card.selectedStream.length > 0 && card.selectedModel.length > 0)
            onClicked: {
                if (liveCtl.active) {
                    liveCtl.stop()
                } else {
                    liveCtl.start(card.selectedStream, card.selectedModel,
                                  parseFloat(windowInput.text), parseFloat(stepInput.text))
                }
            }
        }
    }
}
