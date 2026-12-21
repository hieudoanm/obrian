import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../.."

// Events & annotations tab — marker list + annotation editor form.
Card {
    id: eventsRoot
    Layout.fillWidth: true
    Layout.fillHeight: true

    property string annEditId: ""
    property bool annEditing: false

    function startEdit(ev) {
        annEditing = true
        annEditId = ev.id
        annOnset.text = String(ev.onsetS || 0)
        annDur.text = ev.duration === "—" ? "0" : ev.duration.replace(" s", "")
        annText.text = ev.description
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 12

        // list
        Rectangle {
            Layout.fillWidth: true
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
                        text: "Timeline markers"
                        color: theme.text_muted
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    Item { Layout.fillWidth: true }
                    AppButton { text: "Export…"; kind: "ghost"; onClicked: recordingsTransfer.requestExportAnnotations() }
                    AppButton { text: "BIDS…"; kind: "ghost"; onClicked: recordingsTransfer.requestExportEventsTsv() }
                }
                ListView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    model: recordingsAnnotations.eventRows
                    delegate: Rectangle {
                        width: ListView.view.width
                        height: evText.implicitHeight + 14
                        radius: 6
                        color: evMouse.containsMouse ? theme.hover : "transparent"
                        RowLayout {
                            anchors.fill: parent
                            anchors.leftMargin: 8
                            spacing: 10
                            Badge {
                                text: modelData.kind === "file" ? "file" : "user"
                                kind: modelData.kind === "file" ? "neutral" : "accent"
                            }
                            Text {
                                text: modelData.onset
                                color: theme.text_muted
                                font.pixelSize: 11
                                font.family: "monospace"
                                Layout.preferredWidth: 80
                            }
                            Text {
                                text: modelData.duration
                                color: theme.text_muted
                                font.pixelSize: 11
                                font.family: "monospace"
                                Layout.preferredWidth: 70
                            }
                            Text {
                                id: evText
                                text: modelData.description
                                color: theme.text_secondary
                                font.pixelSize: 12
                                elide: Text.ElideRight
                                Layout.fillWidth: true
                            }
                            Row {
                                visible: modelData.editable
                                spacing: 4
                                AppButton {
                                    text: "Edit"
                                    kind: "ghost"
                                    onClicked: eventsRoot.startEdit(modelData)
                                }
                                AppButton {
                                    text: "Delete"
                                    kind: "ghost"
                                    onClicked: recordingsAnnotations.deleteAnnotation(modelData.id)
                                }
                            }
                        }
                        MouseArea {
                            id: evMouse
                            anchors.fill: parent
                            hoverEnabled: true
                        }
                    }
                }
            }
        }

        // annotation form
        Rectangle {
            Layout.preferredWidth: 250
            Layout.fillHeight: true
            radius: 8
            color: theme.surface_alt
            border.color: theme.line
            ColumnLayout {
                anchors.fill: parent
                anchors.margins: 12
                spacing: 10
                Text {
                    text: eventsRoot.annEditing ? "Edit annotation" : "New annotation"
                    color: theme.text
                    font.pixelSize: 13
                    font.weight: Font.DemiBold
                }
                Text {
                    text: "Stored in OBrian Desktop state — the source file is never modified."
                    color: theme.text_muted
                    font.pixelSize: 11
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
                Input {
                    id: annOnset
                    placeholderText: "Onset (s)"
                    Layout.fillWidth: true
                }
                Input {
                    id: annDur
                    placeholderText: "Duration (s)"
                    Layout.fillWidth: true
                }
                TextArea {
                    id: annText
                    placeholderText: "Description…"
                    color: theme.text
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                    selectByMouse: true
                    background: Rectangle {
                        radius: 7
                        color: theme.bg
                        border.color: theme.border
                    }
                    padding: 8
                    Layout.fillWidth: true
                    Layout.preferredHeight: 56
                }
                RowLayout {
                    Layout.fillWidth: true
                    Item { Layout.fillWidth: true }
                    AppButton {
                        visible: eventsRoot.annEditing
                        text: "Cancel"
                        kind: "ghost"
                        onClicked: { eventsRoot.annEditing = false; eventsRoot.annEditId = "" }
                    }
                    AppButton {
                        text: eventsRoot.annEditing ? "Update" : "Add"
                        onClicked: {
                            var onset = parseFloat(annOnset.text) || 0
                            var dur = parseFloat(annDur.text) || 0
                            var txt = annText.text
                            if (eventsRoot.annEditing) {
                                recordingsAnnotations.updateAnnotation(eventsRoot.annEditId, onset, dur, txt)
                                eventsRoot.annEditing = false
                                eventsRoot.annEditId = ""
                            } else {
                                recordingsAnnotations.addAnnotation(onset, dur, txt)
                            }
                            annOnset.text = ""
                            annDur.text = ""
                            annText.text = ""
                        }
                    }
                }
            }
        }
    }
}
