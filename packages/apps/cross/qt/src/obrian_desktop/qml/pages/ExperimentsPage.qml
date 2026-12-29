import QtQuick
import "../components"
import "../components/experiments"

Item {
    id: page

    // -- browse view ------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: !experimentsCtl.detailVisible
        ExperimentsBrowse { anchors.fill: parent }
    }

    // -- detail view --------------------------------------------------------------
    Item {
        anchors.fill: parent
        visible: experimentsCtl.detailVisible
        ResultDetail { anchors.fill: parent }
    }

    // -- new experiment wizard -----------------------------------------------------
    WizardDialog {}
}
