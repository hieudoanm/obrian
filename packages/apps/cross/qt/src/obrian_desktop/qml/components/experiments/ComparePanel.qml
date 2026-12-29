import QtQuick
import QtQuick.Layouts
import ".."

// Side-by-side comparison of selected .obrian result bundles.
Card {
    id: card
    Layout.fillWidth: true
    visible: experimentsCtl.compareCount > 0

    readonly property int labelW: 120
    readonly property int cellW: 220

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Comparing " + experimentsCtl.compareCount + " result(s)"
                color: theme.text
                font.pixelSize: 13
                font.weight: Font.DemiBold
                Layout.fillWidth: true
            }
            AppButton {
                text: "Clear"
                kind: "ghost"
                onClicked: experimentsCtl.clearCompareResults()
            }
        }

        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.minimumHeight: 120
            clip: true
            contentWidth: tableCol.implicitWidth
            contentHeight: tableCol.implicitHeight

            Column {
                id: tableCol
                spacing: 4
                width: Math.max(card.width - 28, colWidth)

                readonly property int colWidth: card.labelW +
                    experimentsCtl.compareColumns.length * card.cellW

                // header — bundle file names
                Row {
                    spacing: 0
                    Item { width: card.labelW; height: 1 }
                    Repeater {
                        model: experimentsCtl.compareColumns
                        delegate: Text {
                            required property var modelData
                            width: card.cellW
                            text: modelData.title
                            color: theme.accent
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            elide: Text.ElideMiddle
                        }
                    }
                }

                // metric rows
                Repeater {
                    model: experimentsCtl.compareRows
                    delegate: Row {
                        required property var modelData
                        spacing: 0
                        Text {
                            width: card.labelW
                            text: modelData.label
                            color: theme.text_muted
                            font.pixelSize: 11
                            elide: Text.ElideRight
                        }
                        Repeater {
                            model: modelData.cells
                            delegate: Text {
                                required property var modelData
                                width: card.cellW
                                text: modelData
                                color: theme.text
                                font.pixelSize: 11
                                elide: Text.ElideMiddle
                            }
                        }
                    }
                }
            }
        }
    }
}
