import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import "../../components"

// Project metadata editor — name, description, notes; save/delete/export.
Card {
    id: card
    Layout.fillWidth: true
    visible: projectsCtl.hasSelection

    property string nameDraft: ""
    property string descDraft: ""
    property string notesDraft: ""

    // Re-seed drafts whenever the selection or stored values change.
    function syncDrafts() {
        nameDraft = projectsCtl.name
        descDraft = projectsCtl.description
        notesDraft = projectsCtl.notes
    }
    onVisibleChanged: if (visible) syncDrafts()
    Connections {
        target: projectsCtl
        function onSelectionChanged() { card.syncDrafts() }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            spacing: 10
            Input {
                id: nameInput
                Layout.fillWidth: true
                placeholderText: "Project name"
                text: card.nameDraft
                onTextEdited: card.nameDraft = text
            }
            Input {
                id: descInput
                Layout.fillWidth: true
                placeholderText: "Description (optional)"
                text: card.descDraft
                onTextEdited: card.descDraft = text
            }
        }

        // Notes — plain-text research log for the project.
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 110
            radius: 7
            color: theme.bg
            border.color: theme.border
            border.width: 1
            clip: true
            TextArea {
                id: notesArea
                anchors.fill: parent
                anchors.margins: 8
                placeholderText: "Project notes — hypotheses, decisions, findings…"
                color: theme.text
                font.pixelSize: 12
                wrapMode: TextEdit.Wrap
                text: card.notesDraft
                onTextChanged: if (text !== card.notesDraft) card.notesDraft = text
                onEditingFinished: projectsCtl.saveProject(card.nameDraft, card.descDraft, text)
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            AppButton {
                text: "Save"
                iconName: "overview"
                enabled: card.nameDraft.trim() !== ""
                onClicked: projectsCtl.saveProject(card.nameDraft, card.descDraft, card.notesDraft)
            }
            AppButton {
                text: "Export manifest"
                kind: "ghost"
                iconName: "datasets"
                onClicked: card.exportRequested()
            }
            AppButton {
                text: "Archive"
                kind: "ghost"
                onClicked: card.archiveRequested()
            }
            AppButton {
                text: "Import"
                kind: "ghost"
                onClicked: card.importRequested()
            }
            Item { Layout.fillWidth: true }
            AppButton {
                text: "Delete"
                kind: "danger"
                iconName: "error"
                onClicked: card.deleteRequested()
            }
        }
    }

    signal exportRequested()
    signal archiveRequested()
    signal importRequested()
    signal deleteRequested()
}
