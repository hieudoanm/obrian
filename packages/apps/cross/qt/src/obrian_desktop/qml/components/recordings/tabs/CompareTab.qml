import QtQuick
import QtQuick.Layouts
import "../.."

// Compare tab — side-by-side factual metadata diff for two recordings.
Card {
    Layout.fillWidth: true
    Layout.fillHeight: true

    // empty state
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12
        visible: !recordingsCompare.comparisonVisible
        Text {
            Layout.fillWidth: true
            text: "Select another recording from the library to compare metadata side by side. Comparison shows factual differences — matching formats do not imply the recordings are scientifically comparable."
            color: theme.text_secondary
            font.pixelSize: 13
            wrapMode: Text.WordWrap
        }
        AppButton {
            text: "Choose recording…"
            onClicked: recordingsCompare.startCompare()
        }
    }

    // diff table
    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 10
        visible: recordingsCompare.comparisonVisible
        RowLayout {
            Layout.fillWidth: true
            Text {
                text: recordingsCompare.comparisonTitle
                color: theme.text
                font.pixelSize: 14
                font.weight: Font.DemiBold
            }
            Item { Layout.fillWidth: true }
            AppButton { text: "Change…"; kind: "ghost"; onClicked: recordingsCompare.startCompare() }
            AppButton { text: "Clear"; kind: "ghost"; onClicked: recordingsCompare.clearCompare() }
        }
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: 8
            color: theme.bg
            border.color: theme.line
            ListView {
                anchors.fill: parent
                anchors.margins: 8
                clip: true
                model: recordingsCompare.comparisonRows
                delegate: Rectangle {
                    width: ListView.view.width
                    height: 30
                    radius: 5
                    color: modelData.differs ? Qt.rgba(theme.accent.r, theme.accent.g, theme.accent.b, 0.07) : "transparent"
                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        spacing: 14
                        Text {
                            text: modelData.field
                            color: theme.text_muted
                            font.pixelSize: 12
                            Layout.preferredWidth: 160
                        }
                        Text {
                            text: modelData.left
                            color: theme.text
                            font.pixelSize: 12
                            font.family: "monospace"
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                        Text {
                            text: modelData.right
                            color: theme.text_secondary
                            font.pixelSize: 12
                            font.family: "monospace"
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }
                }
            }
        }
    }
}
