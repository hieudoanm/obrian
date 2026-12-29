import QtQuick
import QtQuick.Layouts
import "../.."

// Metadata tab — grouped key/value sections + JSON export.
Card {
    Layout.fillWidth: true
    Layout.fillHeight: true

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10
        RowLayout {
            Layout.fillWidth: true
            Text {
                text: "Structured metadata — export includes inspection details and annotations"
                color: theme.text_muted
                font.pixelSize: 12
            }
            Item { Layout.fillWidth: true }
            AppButton { text: "Export JSON…"; kind: "ghost"; onClicked: recordingsTransfer.requestExportMetadata() }
        }
        Flickable {
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentHeight: metaSectionsCol.implicitHeight
            clip: true
            Column {
                id: metaSectionsCol
                width: parent.width
                spacing: 12
                Repeater {
                    model: recordingsDetail.metadataSections
                    delegate: Rectangle {
                        width: metaSectionsCol.width
                        height: secCol.implicitHeight + 20
                        radius: 8
                        color: theme.surface_alt
                        border.color: theme.line
                        Column {
                            id: secCol
                            anchors.fill: parent
                            anchors.margins: 10
                            spacing: 6
                            Text {
                                text: modelData.title
                                color: theme.text
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                            }
                            Grid {
                                columns: 2
                                columnSpacing: 20
                                rowSpacing: 4
                                Repeater {
                                    model: modelData.rows
                                    delegate: Row {
                                        spacing: 8
                                        Text {
                                            text: modelData.k
                                            color: theme.text_muted
                                            font.pixelSize: 11
                                            font.family: "monospace"
                                            width: 140
                                        }
                                        Text {
                                            text: modelData.v
                                            color: theme.text_secondary
                                            font.pixelSize: 11
                                            font.family: "monospace"
                                            elide: Text.ElideRight
                                            width: Math.min(500, metaSectionsCol.width - 340)
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
