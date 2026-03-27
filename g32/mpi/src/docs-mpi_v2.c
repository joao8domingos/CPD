#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>
#include <float.h>
#define MAX_LINE 65536

#define BLOCK_LOW(id, p, n)  ((id) * (n) / (p))
#define BLOCK_HIGH(id, p, n) (BLOCK_LOW((id) + 1, p, n) - 1)
#define BLOCK_SIZE(id, p, n) (BLOCK_LOW((id) + 1, p, n) - BLOCK_LOW(id, p, n))
#define BLOCK_OWNER(index, p, n) (((p) * ((index) + 1) - 1) / (n))

#define MAX_SIZE_CAB 9000
#define MAX_SIZE_SUB 200

int c, d, s;
double **matrix;

void read_file(char *file) {
    FILE *f = fopen(file, "r");

    if (f == NULL) {
        printf("Error opening file\n");
        exit(1);
    }

    char line[MAX_LINE];
    int count = 0;

    while (fgets(line, MAX_LINE, f) != NULL) {

        if (count == 0) {
            char *cab = strtok(line, " ");
            char *doc = strtok(NULL, " ");
            char *sub = strtok(NULL, " ");

            c = atoi(cab);
            d = atoi(doc);
            s = atoi(sub);

            matrix = malloc(d * sizeof(double *));
            matrix[0] = malloc(d * s * sizeof(double));
            for (int i = 1; i < d; i++) {
                matrix[i] = matrix[0] + i * s;
            }
        }
        else {
            char *id = strtok(line, " ");
            int id_int = atoi(id);

            for (int i = 0; i < s; i++) {
                char *score_s = strtok(NULL, " ");
                double score = atof(score_s);
                matrix[id_int][i] = score;
            }
        }

        count++;
    }

    fclose(f);
}


/*
 * Acumula somas e contagens dos documentos locais no buffer local[].
 * Usa buffers privados por thread para evitar atomics e falsa partilha.
 * Chamada fora de qualquer regiao paralela -- lanca o seu proprio parallel.
 *
 * layout de local[]: [c*s somas de subjects] [c contagens] [1 changed flag]
 * buf_size = c*s + c + 1
 */
static void accumulate_local(double *local, int *cabinet_doc,
                              double *cabinet_sub_count,
                              int local_start, int local_size,
                              int buf_size, int include_changed)
{
    double *matrix_data = matrix[0] + local_start * s;

    memset(local, 0, buf_size * sizeof(double));

    if (c * s < MAX_SIZE_CAB * MAX_SIZE_SUB) {
        /*
         * Ramo pequeno: buffer privado por thread.
         * Cada thread acumula no seu tbuf sem conflitos, depois soma
         * no local partilhado via critical (executado nthreads vezes,
         * nao local_size vezes -- overhead minimo).
         */
        #pragma omp parallel
        {
            double *tbuf = calloc(buf_size, sizeof(double));

            #pragma omp for schedule(dynamic) nowait
            for (int i = 0; i < local_size; i++) {
                double min_dist = DBL_MAX;
                int best_cab = -1;

                for (int j = 0; j < c; j++) {
                    double dist = 0.0;
                    for (int k = 0; k < s; k++) {
                        double diff = matrix_data[i * s + k] - cabinet_sub_count[j * s + k];
                        dist += diff * diff;
                    }
                    if (dist < min_dist) {
                        min_dist = dist;
                        best_cab = j;
                    }
                }

                if (include_changed && best_cab != cabinet_doc[i]) {
                    tbuf[c * s + c] = 1.0;
                    cabinet_doc[i] = best_cab;
                }

                tbuf[c * s + cabinet_doc[i]]++;
                for (int j = 0; j < s; j++) {
                    tbuf[cabinet_doc[i] * s + j] += matrix_data[i * s + j];
                }
            }

            /* Reducao manual: critical executado nthreads vezes */
            #pragma omp critical
            {
                for (int i = 0; i < buf_size; i++) {
                    local[i] += tbuf[i];
                }
            }

            free(tbuf);
        }
        /* barreira implicita no fim do parallel -- so uma por iteracao */
    }
    else {
        /*
         * Ramo grande: atomics adequados quando buf_size e muito grande
         * e a reducao manual via critical tambem seria cara.
         */
        #pragma omp parallel for schedule(guided)
        for (int i = 0; i < local_size; i++) {
            double min_dist = DBL_MAX;
            int best_cab = -1;

            for (int j = 0; j < c; j++) {
                double dist = 0.0;
                for (int k = 0; k < s; k++) {
                    double diff = matrix_data[i * s + k] - cabinet_sub_count[j * s + k];
                    dist += diff * diff;
                }
                if (dist < min_dist) {
                    min_dist = dist;
                    best_cab = j;
                }
            }

            if (include_changed && best_cab != cabinet_doc[i]) {
                #pragma omp atomic write
                local[c * s + c] = 1.0;
                cabinet_doc[i] = best_cab;
            }

            #pragma omp atomic
            local[c * s + cabinet_doc[i]]++;

            for (int j = 0; j < s; j++) {
                #pragma omp atomic
                local[cabinet_doc[i] * s + j] += matrix_data[i * s + j];
            }
        }
    }
}


/*
 * Divide as somas pelos counts para obter os centroides.
 * Chamada fora de qualquer regiao paralela -- lanca o seu proprio parallel.
 */
static void normalize_centroids(double *cabinet_sub_count)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < c; i++) {
        if (cabinet_sub_count[c * s + i] == 0) continue;
        double inv = 1.0 / cabinet_sub_count[c * s + i];
        for (int j = 0; j < s; j++) {
            cabinet_sub_count[i * s + j] *= inv;
        }
    }
}


int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int id, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &id);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 2) {
        if (id == 0) fprintf(stderr, "Usage: %s <input_file>\n", argv[0]);
        MPI_Finalize();
        exit(1);
    }

    char *file = argv[1];
    double elapsed_time = 0.0;

    read_file(file);

    MPI_Barrier(MPI_COMM_WORLD);
    elapsed_time = -MPI_Wtime();

    int local_start = BLOCK_LOW(id, p, d);
    int local_size  = BLOCK_SIZE(id, p, d);

    int *recvcounts = malloc(p * sizeof(int));
    int *displs     = malloc(p * sizeof(int));

    for (int i = 0; i < p; i++) {
        recvcounts[i] = BLOCK_SIZE(i, p, d);
        displs[i]     = BLOCK_LOW(i, p, d);
    }

    int *cabinet_doc = malloc(local_size * sizeof(int));
    for (int i = 0; i < local_size; i++) {
        cabinet_doc[i] = (local_start + i) % c;
    }

    /*
     * buf_size_full  = c*s + c + 1  (somas + counts + changed flag)
     * buf_size_noflg = c*s + c      (somas + counts, sem changed flag)
     *
     * Usamos buf_size_full em ambos os Allreduces para simplificar --
     * no primeiro (inicializacao) o slot do changed flag fica a 0, o que
     * e correcto (nao ha mudancas ainda, apenas inicializamos centroides).
     */
    int buf_size = c * s + c + 1;

    double *cabinet_sub_count = malloc(buf_size * sizeof(double));
    double *local_buf         = malloc(buf_size * sizeof(double));

    /*
     * INICIALIZACAO DOS CENTROIDES
     *
     * Calcula as somas e counts da atribuicao inicial round-robin,
     * faz Allreduce para obter os centroides globais, normaliza.
     * include_changed=0: nao queremos marcar nada como changed aqui.
     */
    accumulate_local(local_buf, cabinet_doc, cabinet_sub_count,
                     local_start, local_size, buf_size, /*include_changed=*/0);

    MPI_Allreduce(local_buf, cabinet_sub_count, buf_size,
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    normalize_centroids(cabinet_sub_count);

    /*
     * LOOP PRINCIPAL
     *
     * Estrutura por iteracao:
     *   1. accumulate_local  -- parallel for, sem barreiras internas
     *   2. MPI_Allreduce     -- fora de qualquer regiao paralela
     *   3. normalize         -- parallel for, sem barreiras internas
     *   4. verificar convergencia
     *
     * Nao ha nenhum omp single nem barreiras intermédias dentro de uma
     * regiao paralela persistente -- era isso que causava 15% de utilizacao
     * dos cores na versao anterior (threads bloqueadas no single/barrier
     * enquanto uma fazia o Allreduce).
     */
    while (1) {
        accumulate_local(local_buf, cabinet_doc, cabinet_sub_count,
                         local_start, local_size, buf_size, /*include_changed=*/1);

        MPI_Allreduce(local_buf, cabinet_sub_count, buf_size,
                      MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        if (cabinet_sub_count[c * s + c] == 0) break;

        normalize_centroids(cabinet_sub_count);
    }

    int *cabinet_doc_global = NULL;
    if (!id)
        cabinet_doc_global = malloc(d * sizeof(int));

    MPI_Gatherv(cabinet_doc, local_size, MPI_INT,
                cabinet_doc_global, recvcounts, displs, MPI_INT,
                0, MPI_COMM_WORLD);

    elapsed_time += MPI_Wtime();

    if (!id) {
        fprintf(stderr, "%.1fs\n", elapsed_time);
        fprintf(stderr, "Number of processes: %d\n", p);

        FILE *fout = fopen("output.txt", "w");
        for (int i = 0; i < d; i++) {
            printf("%d\n", cabinet_doc_global[i]);
            fprintf(fout, "%d\n", cabinet_doc_global[i]);
        }
        fclose(fout);
        free(cabinet_doc_global);
    }

    free(local_buf);
    free(cabinet_sub_count);
    free(cabinet_doc);
    free(recvcounts);
    free(displs);
    free(matrix[0]);
    free(matrix);

    MPI_Finalize();
    return 0;
}