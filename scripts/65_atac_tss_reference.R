.libPaths(c('cleanstart/cache/R-library',.libPaths()))
suppressPackageStartupMessages({library(Signac);library(GenomicRanges)})
set.seed(42)
d <- read.delim('cleanstart/reports/step1/atac_v1/protein_coding_transcripts.tsv')
d <- d[d$seqnames %in% c(paste0('chr',1:19),'chrX','chrY'),]
gtf <- makeGRangesFromDataFrame(d,keep.extra.columns=TRUE)
tss <- GetTSSPositions(gtf)
tss <- unique(tss)
# Explicit 1-based GRanges to 0-based BED conversion; no rtracklayer dependency.
bed <- data.frame(chr=as.character(seqnames(tss)),start=start(tss)-1L,end=end(tss),name=tss$gene_id,score=0,strand=as.character(strand(tss)))
write.table(bed,'cleanstart/reports/step1/atac_v1/protein_coding_tss.bed',sep='\t',quote=FALSE,row.names=FALSE,col.names=FALSE)
writeLines(c(paste('Signac',packageVersion('Signac')),paste('TSS positions',length(tss)),'GENCODE vM25 / mm10; Signac GetTSSPositions; chr1-19,X,Y'), 'cleanstart/reports/step1/atac_v1/tss_reference.txt')
writeLines(capture.output(sessionInfo()),'cleanstart/reports/step1/atac_v1/R_session.txt')
