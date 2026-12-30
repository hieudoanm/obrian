import QtQuick
import QtQuick.Layouts
import "../../components"

// Ranked leaderboard table — avg-rank ordering, errors visible, plus the
// history of past sweeps persisted next to the desktop state.
Card {
    id: card
    Layout.fillWidth: true
    Layout.fillHeight: true
    Layout.minimumHeight: 180

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 8

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Leaderboard"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.Bold
            }
            Text {
                visible: benchCtl.leaderboardMeta.length > 0
                text: " — " + benchCtl.leaderboardMeta
                color: theme.text_muted
                font.pixelSize: 10
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
            Item { Layout.fillWidth: true }
            AppButton {
                text: "History"
                kind: "ghost"
                onClicked: {
                    benchCtl.refreshLeaderboardHistory()
                    historyPopup.open()
                }
            }
        }
        Rectangle { Layout.fillWidth: true; height: 1; color: theme.border }

        // header row
        RowLayout {
            Layout.fillWidth: true
            spacing: 0
            Text { text: "#"; color: theme.text_muted; font.pixelSize: 10; Layout.preferredWidth: 28 }
            Text { text: "Model"; color: theme.text_muted; font.pixelSize: 10; Layout.fillWidth: true }
            Text { text: "Avg rank"; color: theme.text_muted; font.pixelSize: 10; Layout.preferredWidth: 72 }
            Text { text: "Balanced acc"; color: theme.text_muted; font.pixelSize: 10; Layout.preferredWidth: 96 }
        }

        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 1
            model: benchCtl.leaderboardRows

            delegate: Rectangle {
                required property var modelData
                required property int index
                width: ListView.view.width
                height: 28
                radius: 5
                color: rowArea.containsMouse ? theme.hover : "transparent"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 4
                    anchors.rightMargin: 4
                    spacing: 0
                    Text {
                        text: modelData.error ? "✕" : (index + 1)
                        color: modelData.error ? theme.error : theme.text_muted
                        font.pixelSize: 11
                        Layout.preferredWidth: 28
                    }
                    Text {
                        text: modelData.model + (modelData.error ? " — " + modelData.error : "")
                        color: modelData.error ? theme.error : theme.text
                        font.pixelSize: 11
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: modelData.avg_rank !== null ? modelData.avg_rank : "—"
                        color: theme.text
                        font.pixelSize: 11
                        Layout.preferredWidth: 72
                    }
                    Text {
                        text: modelData.accuracy !== null
                              ? (modelData.accuracy * 100).toFixed(1) + "%" : "—"
                        color: theme.text
                        font.pixelSize: 11
                        Layout.preferredWidth: 96
                    }
                }
                MouseArea {
                    id: rowArea
                    anchors.fill: parent
                    hoverEnabled: true
                }
            }

            EmptyState {
                anchors.centerIn: parent
                width: parent.width
                visible: benchCtl.leaderboardRows.length === 0
                iconName: "experiments"
                titleText: "No sweep yet"
                messageText: "Pick a labels CSV above and run a sweep — models ranked by cross-subject balanced accuracy."
            }
        }
    }

    // simple history popup — click a row to render that board
    Rectangle {
        id: historyPopup
        visible: false
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 10
        width: 260
        height: Math.min(220, histCol.implicitHeight + 16)
        radius: 8
        color: theme.surface
        border.color: theme.border
        z: 10

        function open() { visible = true }

        ColumnLayout {
            id: histCol
            anchors.fill: parent
            anchors.margins: 8
            spacing: 4
            RowLayout {
                Layout.fillWidth: true
                Text { text: "Past sweeps"; color: theme.text; font.pixelSize: 11; font.weight: Font.Bold; Layout.fillWidth: true }
                AppButton { text: "✕"; kind: "ghost"; onClicked: historyPopup.visible = false }
            }
            ListView {
                Layout.fillWidth: true
                Layout.preferredHeight: 160
                clip: true
                model: benchCtl.leaderboardHistory
                delegate: Rectangle {
                    required property var modelData
                    width: ListView.view.width
                    height: 30
                    radius: 5
                    color: hArea.containsMouse ? theme.hover : "transparent"
                    ColumnLayout {
                        anchors.fill: parent
                        anchors.margins: 4
                        spacing: 0
                        Text { text: modelData.name; color: theme.text; font.pixelSize: 10; elide: Text.ElideRight; Layout.fillWidth: true }
                        Text { text: modelData.models + " models · " + modelData.date; color: theme.text_muted; font.pixelSize: 9 }
                    }
                    MouseArea {
                        id: hArea
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            benchCtl.loadLeaderboard(modelData.path)
                            historyPopup.visible = false
                        }
                    }
                }
            }
        }
    }
}
