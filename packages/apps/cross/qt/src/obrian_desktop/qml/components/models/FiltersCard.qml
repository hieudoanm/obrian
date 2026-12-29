import QtQuick
import QtQuick.Layouts
import ".."

// Modality + install-status filter chips for the Models browse view.
Card {
    id: root
    property string modalityKey: ""
    property string statusKey: "all"

    Layout.fillWidth: true
    Layout.preferredHeight: filtersCol.implicitHeight + 24

    ColumnLayout {
        id: filtersCol
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10

        RowLayout {
            spacing: 8
            Text { text: "Modality"; color: theme.text_muted; font.pixelSize: 12; Layout.preferredWidth: 70 }
            Row {
                spacing: 6
                Repeater {
                    model: [
                        { key: "", label: "All" },
                        { key: "eeg", label: "EEG" },
                        { key: "meg", label: "MEG" },
                        { key: "ieeg", label: "iEEG" },
                        { key: "fnirs", label: "fNIRS" },
                        { key: "fmri", label: "fMRI" }
                    ]
                    delegate: Chip {
                        chipText: modelData.label
                        checked: root.modalityKey === modelData.key
                        onClicked: {
                            root.modalityKey = modelData.key
                            modelsCtl.setModality(modelData.key)
                        }
                    }
                }
            }
        }
        RowLayout {
            spacing: 8
            Text { text: "Install"; color: theme.text_muted; font.pixelSize: 12; Layout.preferredWidth: 70 }
            Row {
                spacing: 6
                Repeater {
                    model: [
                        { key: "all", label: "All" },
                        { key: "installed", label: "Installed" },
                        { key: "not_installed", label: "Not installed" }
                    ]
                    delegate: Chip {
                        chipText: modelData.label
                        checked: root.statusKey === modelData.key
                        onClicked: {
                            root.statusKey = modelData.key
                            modelsCtl.setStatusFilter(modelData.key)
                        }
                    }
                }
            }
        }
    }
}
