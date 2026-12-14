import QtQuick
import QtQuick.Layouts
import QtQuick.Controls
import Qt.labs.platform as Labs
import "../components"
import "../components/projects"

Item {
    id: page

    // Pending delete target for the confirm dialog.
    property string pendingDeleteId: ""

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 16

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            Text {
                text: "Projects"
                color: theme.text
                font.pixelSize: 24
                font.weight: Font.Bold
                font.letterSpacing: -0.3
            }
            Text {
                text: "Group recordings, datasets, pipelines, results and benchmark runs into research projects — with notes and portable manifest/archive export."
                color: theme.text_secondary
                font.pixelSize: 13
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 16

            ProjectList {
                Layout.preferredWidth: 300
                Layout.fillHeight: true
                onNewProjectRequested: newDialog.open()
            }

            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 12
                visible: projectsCtl.hasSelection

                ProjectMeta {
                    Layout.fillWidth: true
                    onExportRequested: { exportDialog.asArchive = false; exportDialog.open() }
                    onArchiveRequested: { exportDialog.asArchive = true; exportDialog.open() }
                    onImportRequested: importDialog.open()
                    onDeleteRequested: {
                        page.pendingDeleteId = projectsCtl.selectedId
                        deleteDialog.open()
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8
                    CheckBox {
                        id: privacyPaths
                        text: "Privacy export: relative paths only"
                        checked: false
                    }
                    Text {
                        text: "Applied to archive export — local paths become relative to the OBrian home or are reduced to filenames."
                        color: theme.text_muted
                        font.pixelSize: 11
                        wrapMode: Text.WrapAnywhere
                        Layout.fillWidth: true
                    }
                }
                WorkspacePanel {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    onAddRequested: addDialog.open()
                }

                Item {
                    visible: !projectsCtl.hasSelection
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    EmptyState {
                        anchors.centerIn: parent
                        width: parent.width
                        iconName: "recordings"
                        titleText: "No project selected"
                        messageText: "Pick a project on the left, or create a new one."
                    }
                }
            }
        }
    }

    // -- dialogs ---------------------------------------------------------------

    Dialog {
        id: newDialog
        modal: true
        anchors.centerIn: parent
        width: 420
        padding: 16
        title: "New project"
        background: Rectangle { radius: 10; color: theme.surface; border.color: theme.border }
        header: Text {
            text: "New project"
            color: theme.text
            font.pixelSize: 15
            font.weight: Font.DemiBold
            padding: 16
        }
        contentItem: ColumnLayout {
            spacing: 10
            Input { id: newName; Layout.fillWidth: true; placeholderText: "Project name" }
            Input { id: newDesc; Layout.fillWidth: true; placeholderText: "Description (optional)" }
            RowLayout {
                Layout.fillWidth: true
                AppButton {
                    text: "Cancel"; kind: "ghost"; Layout.fillWidth: true
                    onClicked: newDialog.close()
                }
                AppButton {
                    text: "Create"; Layout.fillWidth: true
                    enabled: newName.text.trim() !== ""
                    onClicked: {
                        projectsCtl.createProject(newName.text.trim(), newDesc.text.trim())
                        newName.text = ""; newDesc.text = ""
                        newDialog.close()
                    }
                }
            }
        }
    }

    ConfirmDialog {
        id: deleteDialog
        dialogTitle: "Delete project"
        itemName: projectsCtl.name
        message: "Delete this project and its item associations? Recordings, datasets and runs themselves are not touched."
        dangerText: "Delete"
        onConfirmed: projectsCtl.deleteProject()
    }

    AddItemDialog { id: addDialog }

    Labs.FolderDialog {
        id: exportDialog
        title: "Export project manifest"
        property bool asArchive: false
        onAccepted: {
            if (asArchive)
                projectsCtl.exportProjectArchive(selectedFolder, false, privacyPaths.checked ? "relative" : "full")
            else
                projectsCtl.exportProject(selectedFolder)
        }
    }



    Labs.FileDialog {
        id: importDialog
        title: "Import project archive"
        nameFilters: ["OBrian project archive (*.obrian-project.zip)", "All files (*)"]
        onAccepted: projectsCtl.importProjectArchive(selectedFile)
    }

    Connections {
        target: projectsCtl
        function onErrorOccurred(msg) { app.notify("Projects", msg) }
        function onProjectExported(path) {
            app.setStatus("Project exported: " + path)
        }
    }
}
