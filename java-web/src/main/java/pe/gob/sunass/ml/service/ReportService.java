package pe.gob.sunass.ml.service;

import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.lowagie.text.*;
import com.lowagie.text.Font;
import com.lowagie.text.pdf.*;
import java.awt.Color;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.time.format.DateTimeFormatter;
import java.util.List;
import java.util.Map;
import org.apache.poi.ss.usermodel.*;
import org.apache.poi.ss.usermodel.Cell;
import org.apache.poi.ss.usermodel.Row;
import org.apache.poi.xssf.usermodel.XSSFWorkbook;
import org.springframework.stereotype.Service;
import pe.gob.sunass.ml.entity.ClaimClassification;
import pe.gob.sunass.ml.entity.DatasetRun;
import pe.gob.sunass.ml.entity.PerturbationRun;
import pe.gob.sunass.ml.entity.TrainingRun;

/**
 * Servicio de generación de informes técnicos descargables en formato PDF y Excel (.xlsx) (Módulo 9).
 */
@Service
public class ReportService {

    private static final DateTimeFormatter FMT = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");
    private final ObjectMapper objectMapper;

    public ReportService(ObjectMapper objectMapper) {
        this.objectMapper = objectMapper;
    }

    public byte[] generatePdfReport(
            DatasetRun datasetRun,
            TrainingRun trainingRun,
            PerturbationRun perturbationRun,
            List<ClaimClassification> classifications) throws IOException {

        try (ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            Document doc = new Document(PageSize.A4, 36, 36, 42, 42);
            PdfWriter writer = PdfWriter.getInstance(doc, out);
            doc.open();

            Color navy = new Color(13, 45, 92);
            Color sky = new Color(37, 99, 235);
            Color lightBg = new Color(241, 245, 249);
            Color border = new Color(203, 213, 225);

            Font titleFont = new Font(Font.HELVETICA, 16, Font.BOLD, navy);
            Font subtitleFont = new Font(Font.HELVETICA, 10, Font.NORMAL, Color.DARK_GRAY);
            Font h2Font = new Font(Font.HELVETICA, 12, Font.BOLD, navy);
            Font thFont = new Font(Font.HELVETICA, 9, Font.BOLD, Color.WHITE);
            Font tdFont = new Font(Font.HELVETICA, 9, Font.NORMAL, Color.BLACK);
            Font boldFont = new Font(Font.HELVETICA, 9, Font.BOLD, Color.BLACK);

            Paragraph title = new Paragraph("INFORME TÉCNICO SUNASS-ML", titleFont);
            doc.add(title);
            doc.add(new Paragraph(
                    "Categorización y Enrutamiento Experimental de Reclamos en Servicios de Saneamiento (TRASS)",
                    subtitleFont));
            doc.add(new Paragraph(" "));

            // 1. Resumen del Dataset
            doc.add(new Paragraph("1. Resumen del Dataset Oficial", h2Font));
            if (datasetRun != null) {
                PdfPTable t1 = new PdfPTable(2);
                t1.setWidthPercentage(100);
                t1.setSpacingBefore(6);
                t1.setSpacingAfter(10);
                addKvRow(t1, "Archivo procesado", datasetRun.getFilename() + " (" + datasetRun.getFileType() + ")", boldFont, tdFont, lightBg, border);
                addKvRow(t1, "Registros / Columnas", datasetRun.getRowCount() + " filas × " + datasetRun.getColCount() + " columnas", boldFont, tdFont, Color.WHITE, border);
                addKvRow(t1, "Valores nulos / Duplicados", datasetRun.getNullCount() + " nulos | " + datasetRun.getDuplicateCount() + " duplicados", boldFont, tdFont, lightBg, border);
                addKvRow(t1, "Variable objetivo", datasetRun.getTargetColumn(), boldFont, tdFont, Color.WHITE, border);
                addKvRow(t1, "Fecha de carga", datasetRun.getUploadedAt().format(FMT), boldFont, tdFont, lightBg, border);
                doc.add(t1);
            } else {
                doc.add(new Paragraph("No hay registros de dataset cargados aún.", tdFont));
            }

            // 2. Preprocesamiento y Matrices Dispersas
            doc.add(new Paragraph("2. Preprocesamiento de Datos y Matrices Dispersas", h2Font));
            if (trainingRun != null) {
                Map<String, Object> prep = parseMap(trainingRun.getPreprocessingJson());
                PdfPTable t2 = new PdfPTable(2);
                t2.setWidthPercentage(100);
                t2.setSpacingBefore(6);
                t2.setSpacingAfter(10);
                addKvRow(t2, "Partición Train / Test", trainingRun.getTrainRows() + " entrenamiento / " + trainingRun.getTestRows() + " prueba", boldFont, tdFont, lightBg, border);
                addKvRow(t2, "Variables generadas", String.valueOf(trainingRun.getFeaturesGenerated()), boldFont, tdFont, Color.WHITE, border);
                addKvRow(t2, "Dispersión matriz CSR", String.format("%.2f %%", trainingRun.getMatrixSparsityPct()), boldFont, tdFont, lightBg, border);
                addKvRow(t2, "Tiempo de preprocesamiento", String.format("%.2f ms", trainingRun.getPreprocessingTimeMs()), boldFont, tdFont, Color.WHITE, border);
                addKvRow(t2, "Memoria dispersa vs densa", prep.get("memory_sparse_kb") + " KB vs " + prep.get("memory_dense_equivalent_kb") + " KB", boldFont, tdFont, lightBg, border);
                addKvRow(t2, "Columnas excluidas (leakage)", String.valueOf(prep.getOrDefault("excluded_leakage_columns", "[]")), boldFont, tdFont, Color.WHITE, border);
                doc.add(t2);

                // 3. Comparación de Algoritmos
                doc.add(new Paragraph("3. Comparación de Algoritmos de Machine Learning", h2Font));
                List<Map<String, Object>> metrics = parseList(trainingRun.getMetricsJson());
                PdfPTable t3 = new PdfPTable(8);
                t3.setWidthPercentage(100);
                t3.setWidths(new float[]{2.1f, 1.0f, 1.1f, 1.1f, 1.1f, 1.1f, 1.0f, 1.2f});
                t3.setSpacingBefore(6);
                t3.setSpacingAfter(8);
                String[] headers = {"Algoritmo", "Accuracy", "F1-Macro", "F1-Weight", "Prec-Macro", "Rec-Macro", "Train(ms)", "Explicab."};
                for (String h : headers) {
                    PdfPCell c = new PdfPCell(new Phrase(h, thFont));
                    c.setBackgroundColor(navy);
                    c.setPadding(5);
                    t3.addCell(c);
                }
                for (Map<String, Object> m : metrics) {
                    addCell(t3, String.valueOf(m.get("algorithm")), boldFont, Color.WHITE, border);
                    addCell(t3, fmtNum(m.get("accuracy")), tdFont, Color.WHITE, border);
                    addCell(t3, fmtNum(m.get("f1_macro")), tdFont, Color.WHITE, border);
                    addCell(t3, fmtNum(m.get("f1_weighted")), tdFont, Color.WHITE, border);
                    addCell(t3, fmtNum(m.get("precision_macro")), tdFont, Color.WHITE, border);
                    addCell(t3, fmtNum(m.get("recall_macro")), tdFont, Color.WHITE, border);
                    addCell(t3, String.valueOf(m.get("train_time_ms")), tdFont, Color.WHITE, border);
                    addCell(t3, String.valueOf(m.get("explainability")), tdFont, Color.WHITE, border);
                }
                doc.add(t3);

                // Gráfico vectorial comparativo (Accuracy y F1-Macro)
                drawBarChart(writer, doc, metrics, navy, sky);

                // Modelo Ganador
                doc.add(new Paragraph("4. Modelo Ganador", h2Font));
                Paragraph winP = new Paragraph(
                        "Algoritmo ganador: " + trainingRun.getWinningAlgorithm() + "\n"
                        + (trainingRun.getWinningReason() != null ? trainingRun.getWinningReason() : ""),
                        tdFont);
                winP.setSpacingBefore(4);
                winP.setSpacingAfter(10);
                doc.add(winP);
            }

            // 5. Análisis de Robustez
            doc.add(new Paragraph("5. Análisis de Perturbación y Robustez", h2Font));
            if (perturbationRun != null) {
                Map<String, Object> rob = parseMap(perturbationRun.getResultsJson());
                doc.add(new Paragraph(
                        "Variable perturbada: " + perturbationRun.getTargetFeature()
                        + " | Tasa: " + String.format("%.0f%%", perturbationRun.getPerturbationRate() * 100)
                        + " | Algoritmo más estable: " + perturbationRun.getMostStableAlgorithm(),
                        tdFont));
                @SuppressWarnings("unchecked")
                List<Map<String, Object>> scenarios = (List<Map<String, Object>>) rob.get("scenarios");
                if (scenarios != null) {
                    PdfPTable t5 = new PdfPTable(6);
                    t5.setWidthPercentage(100);
                    t5.setSpacingBefore(6);
                    t5.setSpacingAfter(10);
                    for (String h : new String[]{"Escenario", "Algoritmo", "Acc Orig", "Acc Pert", "F1 Orig->Pert", "Var F1 %"}) {
                        PdfPCell c = new PdfPCell(new Phrase(h, thFont));
                        c.setBackgroundColor(navy);
                        c.setPadding(4);
                        t5.addCell(c);
                    }
                    for (Map<String, Object> sc : scenarios) {
                        @SuppressWarnings("unchecked")
                        List<Map<String, Object>> resList = (List<Map<String, Object>>) sc.get("results");
                        if (resList != null) {
                            for (Map<String, Object> r : resList) {
                                addCell(t5, String.valueOf(sc.get("scenario_label")), tdFont, Color.WHITE, border);
                                addCell(t5, String.valueOf(r.get("algorithm")), boldFont, Color.WHITE, border);
                                addCell(t5, fmtNum(r.get("accuracy_original")), tdFont, Color.WHITE, border);
                                addCell(t5, fmtNum(r.get("accuracy_perturbed")), tdFont, Color.WHITE, border);
                                addCell(t5, fmtNum(r.get("f1_original")) + " -> " + fmtNum(r.get("f1_perturbed")), tdFont, Color.WHITE, border);
                                addCell(t5, r.get("f1_variation_pct") + "%", tdFont, Color.WHITE, border);
                            }
                        }
                    }
                    doc.add(t5);
                }
            } else {
                doc.add(new Paragraph("Aún no se ha ejecutado una prueba de perturbación.", tdFont));
            }

            // 6. Conclusiones Técnicas
            doc.add(new Paragraph("6. Conclusiones Técnicas", h2Font));
            doc.add(new Paragraph(
                    "• Se aplicó preprocesamiento con matrices dispersas CSR y agrupación de categorías poco frecuentes sin fuga de información (excluyendo NUMERO_RESOLUCION).\n"
                    + "• Los tres algoritmos (SVM Lineal, KNN y Árbol de Decisión) fueron entrenados y evaluados sobre los mismos conjuntos de entrenamiento y prueba.\n"
                    + "• Las predicciones constituyen un sistema de apoyo experimental para revisión humana; el enrutamiento administrativo oficial en SUNASS requiere validar materia y volumen reclamado (m3).\n"
                    + "• Total de reclamos clasificados registrados en historial: " + (classifications != null ? classifications.size() : 0) + ".",
                    tdFont));

            doc.close();
            return out.toByteArray();
        }
    }

    public byte[] generateExcelReport(
            DatasetRun datasetRun,
            TrainingRun trainingRun,
            PerturbationRun perturbationRun,
            List<ClaimClassification> classifications) throws IOException {

        try (Workbook wb = new XSSFWorkbook(); ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            CellStyle headerStyle = wb.createCellStyle();
            org.apache.poi.ss.usermodel.Font hf = wb.createFont();
            hf.setBold(true);
            hf.setColor(IndexedColors.WHITE.getIndex());
            headerStyle.setFont(hf);
            headerStyle.setFillForegroundColor(IndexedColors.DARK_BLUE.getIndex());
            headerStyle.setFillPattern(FillPatternType.SOLID_FOREGROUND);

            // Hoja 1: Resumen y Preprocesamiento
            Sheet s1 = wb.createSheet("Resumen_y_Preprocesamiento");
            int rIdx = 0;
            Row hRow = s1.createRow(rIdx++);
            createHeaderCell(hRow, 0, "Sección / Métrica", headerStyle);
            createHeaderCell(hRow, 1, "Valor", headerStyle);

            if (datasetRun != null) {
                rIdx = addExcelRow(s1, rIdx, "Dataset", datasetRun.getFilename() + " (" + datasetRun.getFileType() + ")");
                rIdx = addExcelRow(s1, rIdx, "Filas x Columnas", datasetRun.getRowCount() + " x " + datasetRun.getColCount());
                rIdx = addExcelRow(s1, rIdx, "Nulos / Duplicados", datasetRun.getNullCount() + " / " + datasetRun.getDuplicateCount());
                rIdx = addExcelRow(s1, rIdx, "Variable Objetivo", datasetRun.getTargetColumn());
            }
            if (trainingRun != null) {
                rIdx = addExcelRow(s1, rIdx, "Algoritmo Ganador", trainingRun.getWinningAlgorithm());
                rIdx = addExcelRow(s1, rIdx, "Motivo Ganador", trainingRun.getWinningReason());
                rIdx = addExcelRow(s1, rIdx, "Train / Test", trainingRun.getTrainRows() + " / " + trainingRun.getTestRows());
                rIdx = addExcelRow(s1, rIdx, "Variables Generadas", String.valueOf(trainingRun.getFeaturesGenerated()));
                rIdx = addExcelRow(s1, rIdx, "Dispersión Matriz (%)", String.valueOf(trainingRun.getMatrixSparsityPct()));
                rIdx = addExcelRow(s1, rIdx, "Tiempo Preprocesamiento (ms)", String.valueOf(trainingRun.getPreprocessingTimeMs()));
            }
            s1.autoSizeColumn(0);
            s1.autoSizeColumn(1);

            // Hoja 2: Comparación Algoritmos
            Sheet s2 = wb.createSheet("Comparacion_Algoritmos");
            Row mHead = s2.createRow(0);
            String[] mCols = {"Algoritmo", "Accuracy", "Precision Macro", "Recall Macro", "F1 Macro",
                "Precision Weighted", "Recall Weighted", "F1 Weighted", "Train (ms)", "Inferencia (ms)", "Explicabilidad"};
            for (int i = 0; i < mCols.length; i++) {
                createHeaderCell(mHead, i, mCols[i], headerStyle);
            }
            if (trainingRun != null) {
                List<Map<String, Object>> metrics = parseList(trainingRun.getMetricsJson());
                int mr = 1;
                for (Map<String, Object> m : metrics) {
                    Row row = s2.createRow(mr++);
                    row.createCell(0).setCellValue(String.valueOf(m.get("algorithm")));
                    row.createCell(1).setCellValue(toDouble(m.get("accuracy")));
                    row.createCell(2).setCellValue(toDouble(m.get("precision_macro")));
                    row.createCell(3).setCellValue(toDouble(m.get("recall_macro")));
                    row.createCell(4).setCellValue(toDouble(m.get("f1_macro")));
                    row.createCell(5).setCellValue(toDouble(m.get("precision_weighted")));
                    row.createCell(6).setCellValue(toDouble(m.get("recall_weighted")));
                    row.createCell(7).setCellValue(toDouble(m.get("f1_weighted")));
                    row.createCell(8).setCellValue(toDouble(m.get("train_time_ms")));
                    row.createCell(9).setCellValue(toDouble(m.get("inference_time_ms")));
                    row.createCell(10).setCellValue(String.valueOf(m.get("explainability")));
                }
            }
            for (int i = 0; i < mCols.length; i++) {
                s2.autoSizeColumn(i);
            }

            // Hoja 3: Robustez
            Sheet s3 = wb.createSheet("Analisis_Robustez");
            Row rHead = s3.createRow(0);
            String[] rCols = {"Escenario", "Variable", "Algoritmo", "Acc Original", "Acc Perturbado", "Var Acc %", "F1 Original", "F1 Perturbado", "Var F1 %"};
            for (int i = 0; i < rCols.length; i++) {
                createHeaderCell(rHead, i, rCols[i], headerStyle);
            }
            if (perturbationRun != null) {
                Map<String, Object> rob = parseMap(perturbationRun.getResultsJson());
                @SuppressWarnings("unchecked")
                List<Map<String, Object>> scenarios = (List<Map<String, Object>>) rob.get("scenarios");
                int rr = 1;
                if (scenarios != null) {
                    for (Map<String, Object> sc : scenarios) {
                        @SuppressWarnings("unchecked")
                        List<Map<String, Object>> resList = (List<Map<String, Object>>) sc.get("results");
                        if (resList != null) {
                            for (Map<String, Object> r : resList) {
                                Row row = s3.createRow(rr++);
                                row.createCell(0).setCellValue(String.valueOf(sc.get("scenario_label")));
                                row.createCell(1).setCellValue(perturbationRun.getTargetFeature());
                                row.createCell(2).setCellValue(String.valueOf(r.get("algorithm")));
                                row.createCell(3).setCellValue(toDouble(r.get("accuracy_original")));
                                row.createCell(4).setCellValue(toDouble(r.get("accuracy_perturbed")));
                                row.createCell(5).setCellValue(toDouble(r.get("accuracy_variation_pct")));
                                row.createCell(6).setCellValue(toDouble(r.get("f1_original")));
                                row.createCell(7).setCellValue(toDouble(r.get("f1_perturbed")));
                                row.createCell(8).setCellValue(toDouble(r.get("f1_variation_pct")));
                            }
                        }
                    }
                }
            }
            for (int i = 0; i < rCols.length; i++) {
                s3.autoSizeColumn(i);
            }

            // Hoja 4: Reclamos Clasificados
            Sheet s4 = wb.createSheet("Reclamos_Clasificados");
            Row cHead = s4.createRow(0);
            String[] cCols = {"ID", "Expediente", "Empresa Prestadora", "Algoritmo", "Categoría Predicha", "Confianza", "Fecha"};
            for (int i = 0; i < cCols.length; i++) {
                createHeaderCell(cHead, i, cCols[i], headerStyle);
            }
            if (classifications != null) {
                int cr = 1;
                for (ClaimClassification cc : classifications) {
                    Row row = s4.createRow(cr++);
                    row.createCell(0).setCellValue(cc.getId());
                    row.createCell(1).setCellValue(cc.getExpediente());
                    row.createCell(2).setCellValue(cc.getEmpresaPrestadora());
                    row.createCell(3).setCellValue(cc.getAlgorithmUsed());
                    row.createCell(4).setCellValue(cc.getPredictedCategory());
                    row.createCell(5).setCellValue(cc.getConfidence() != null ? cc.getConfidence() : 0.0);
                    row.createCell(6).setCellValue(cc.getCreatedAt().format(FMT));
                }
            }
            for (int i = 0; i < cCols.length; i++) {
                s4.autoSizeColumn(i);
            }

            wb.write(out);
            return out.toByteArray();
        }
    }

    private void drawBarChart(PdfWriter writer, Document doc, List<Map<String, Object>> metrics, Color navy, Color sky) throws DocumentException {
        if (metrics == null || metrics.isEmpty()) {
            return;
        }
        PdfPTable chartBox = new PdfPTable(1);
        chartBox.setWidthPercentage(100);
        chartBox.setSpacingAfter(10);
        PdfPCell cell = new PdfPCell();
        cell.setPadding(8);
        cell.setBorderColor(new Color(203, 213, 225));
        cell.addElement(new Paragraph("Comparativo Visual: Accuracy (azul oscuro) vs F1-Macro (azul claro)",
                new Font(Font.HELVETICA, 9, Font.BOLD, navy)));

        for (Map<String, Object> m : metrics) {
            String algo = String.valueOf(m.get("algorithm"));
            double acc = toDouble(m.get("accuracy"));
            double f1 = toDouble(m.get("f1_macro"));
            Paragraph lbl = new Paragraph(
                    String.format("%s — Accuracy: %.2f%% | F1-Macro: %.2f%%", algo, acc * 100.0, f1 * 100.0),
                    new Font(Font.HELVETICA, 8, Font.NORMAL, Color.DARK_GRAY));
            lbl.setSpacingBefore(4);
            cell.addElement(lbl);

            PdfPTable barRow = new PdfPTable(2);
            barRow.setWidthPercentage(100);
            float accPct = Math.max(2f, Math.min(100f, (float) (acc * 100.0)));
            PdfPCell filled = new PdfPCell(new Phrase(" "));
            filled.setBackgroundColor(navy);
            filled.setBorder(Rectangle.NO_BORDER);
            filled.setFixedHeight(6f);
            PdfPCell empty = new PdfPCell(new Phrase(" "));
            empty.setBackgroundColor(new Color(226, 232, 240));
            empty.setBorder(Rectangle.NO_BORDER);
            empty.setFixedHeight(6f);
            barRow.setWidths(new float[]{accPct, Math.max(0.5f, 100f - accPct)});
            barRow.addCell(filled);
            barRow.addCell(empty);
            cell.addElement(barRow);

            PdfPTable barRow2 = new PdfPTable(2);
            barRow2.setWidthPercentage(100);
            barRow2.setSpacingBefore(2);
            float f1Pct = Math.max(2f, Math.min(100f, (float) (f1 * 100.0)));
            PdfPCell filled2 = new PdfPCell(new Phrase(" "));
            filled2.setBackgroundColor(sky);
            filled2.setBorder(Rectangle.NO_BORDER);
            filled2.setFixedHeight(6f);
            PdfPCell empty2 = new PdfPCell(new Phrase(" "));
            empty2.setBackgroundColor(new Color(226, 232, 240));
            empty2.setBorder(Rectangle.NO_BORDER);
            empty2.setFixedHeight(6f);
            barRow2.setWidths(new float[]{f1Pct, Math.max(0.5f, 100f - f1Pct)});
            barRow2.addCell(filled2);
            barRow2.addCell(empty2);
            cell.addElement(barRow2);
        }
        chartBox.addCell(cell);
        doc.add(chartBox);
    }

    private void addKvRow(PdfPTable table, String k, String v, Font kf, Font vf, Color bg, Color border) {
        PdfPCell c1 = new PdfPCell(new Phrase(k, kf));
        c1.setBackgroundColor(bg);
        c1.setBorderColor(border);
        c1.setPadding(5);
        PdfPCell c2 = new PdfPCell(new Phrase(v != null ? v : "", vf));
        c2.setBackgroundColor(bg);
        c2.setBorderColor(border);
        c2.setPadding(5);
        table.addCell(c1);
        table.addCell(c2);
    }

    private void addCell(PdfPTable table, String text, Font f, Color bg, Color border) {
        PdfPCell c = new PdfPCell(new Phrase(text != null ? text : "", f));
        c.setBackgroundColor(bg);
        c.setBorderColor(border);
        c.setPadding(4);
        table.addCell(c);
    }

    private void createHeaderCell(Row row, int col, String text, CellStyle style) {
        Cell c = row.createCell(col);
        c.setCellValue(text);
        c.setCellStyle(style);
    }

    private int addExcelRow(Sheet sheet, int idx, String k, String v) {
        Row row = sheet.createRow(idx);
        row.createCell(0).setCellValue(k);
        row.createCell(1).setCellValue(v != null ? v : "");
        return idx + 1;
    }

    private Map<String, Object> parseMap(String json) {
        try {
            return objectMapper.readValue(json, new TypeReference<>() {});
        } catch (Exception e) {
            return Map.of();
        }
    }

    private List<Map<String, Object>> parseList(String json) {
        try {
            return objectMapper.readValue(json, new TypeReference<>() {});
        } catch (Exception e) {
            return List.of();
        }
    }

    private double toDouble(Object o) {
        if (o instanceof Number n) return n.doubleValue();
        try {
            return o != null ? Double.parseDouble(o.toString()) : 0.0;
        } catch (NumberFormatException e) {
            return 0.0;
        }
    }

    private String fmtNum(Object o) {
        return String.format("%.4f", toDouble(o));
    }
}
