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

            // Coalescent memory allocation
            matrix = malloc(d * sizeof(double *));

            matrix[0] = malloc(d * s * sizeof(double));

            for (int i = 1; i < d; i++)
            {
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


void new_cab_doc( double *local_buf_count, double *local_buf_cabinet_sub, double *global_buf_count, double *global_buf_cabinet_sub, int *cabinet_doc,int local_start, int local_size) {
    #pragma omp single
    {
    //memset(local, 0, (c * s + c + 1) * sizeof(double));
    memset(local_buf_count, 0, (c + 1) * sizeof(double));
    memset(local_buf_cabinet_sub, 0, (c * s) * sizeof(double));
    }

    double *matrix_data = matrix[0] + local_start * s;

    if (c * s < MAX_SIZE_CAB * MAX_SIZE_SUB) {
        #pragma omp for schedule(dynamic) reduction(+:local_buf_count[:c + 1]) //reduction(+:local[:c * s + c + 1])
        for (int i = 0; i < local_size; i++) {
            double min_dist = DBL_MAX;
            int best_cab = -1;

            for (int j = 0; j < c; j++) {
                double dist = 0.0;

                //#pragma omp simd reduction(+:dist)
                for (int k = 0; k < s; k++) {
                    //double diff = matrix_data[i * s + k] - cabinet_sub_count[j * s + k];
                    double diff = matrix_data[i * s + k] - global_buf_cabinet_sub[j * s + k];
                    dist += diff * diff;
                }

                if (dist < min_dist) {
                    min_dist = dist;
                    best_cab = j;
                }
            }

            if (best_cab != cabinet_doc[i]) {
                local_buf_count[c] = 1.0;
                cabinet_doc[i] = best_cab;
            }

            //local[c * s + cabinet_doc[i]]++;
            local_buf_count[cabinet_doc[i]]++;
            
            for (int j = 0; j < s; j++) {
                //local[cabinet_doc[i] * s + j] += matrix_data[i * s + j];
                #pragma omp atomic
                local_buf_cabinet_sub[cabinet_doc[i] * s + j] += matrix_data[i * s + j];
            }
        }
    }
    /*
    else {
        #pragma omp for schedule(guided) //schedule(dynamic)
        for (int i = 0; i < local_size; i++) {
            double min_dist = DBL_MAX;
            int best_cab = -1;

            for (int j = 0; j < c; j++) {
                double dist = 0.0;

                //#pragma omp simd reduction(+:dist)
                for (int k = 0; k < s; k++) {
                    //double diff = matrix[local_start + i][k] - cabinet_sub_count[j * s + k];
                    double diff = matrix_data[i * s + k] - cabinet_sub_count[j * s + k];
                    dist += diff * diff;
                }

                if (dist < min_dist) {
                    min_dist = dist;
                    best_cab = j;
                }
            }

            if (best_cab != cabinet_doc[i]) {
                //local_changed = 1;
                #pragma omp atomic write
                local[c * s + c] = 1.0;
                cabinet_doc[i] = best_cab;
            }

            #pragma omp atomic
            local[c * s + cabinet_doc[i]]++;
            
            for (int j = 0; j < s; j++) {
                //local[cabinet_doc[i] * s + j] += matrix[local_start + i][j];
                #pragma omp atomic
                local[cabinet_doc[i] * s + j] += matrix_data[i * s + j];
            }
        }
    }
    */


    #pragma omp single
    {
    //MPI_Allreduce(local, cabinet_sub_count, c * s + c + 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_buf_count, global_buf_count, c, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_buf_cabinet_sub, global_buf_cabinet_sub, c * s, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }

    #pragma omp for schedule(dynamic) //schedule(static)
    for (int i = 0; i < c; i++) {

        if (global_buf_count[i] == 0) {
            continue;
        }

        //double inv = 1.0 / cabinet_sub_count[c * s + i];
        double inv = 1.0 / global_buf_count[i];

        //#pragma omp simd
        for (int j = 0; j < s; j++) {
            //cabinet_sub_count[i * s + j] *= inv;
            global_buf_cabinet_sub[i * s + j] *= inv;
        }
    }

}



void update_centroids( double *global_buf_cabinet_sub, double *global_buf_count, double *local_buf_count, double *local_buf_cabinet_sub, int *cabinet_doc, int local_start, int local_size) {

    #pragma omp single
    {
    memset(local_buf_count, 0, (c + 1) * sizeof(double));
    memset(local_buf_cabinet_sub, 0, (c * s) * sizeof(double));
    }

    // sum scores
    if (c * s < MAX_SIZE_CAB * MAX_SIZE_SUB) {
        #pragma omp for reduction(+:local_buf_cabinet_sub[:c * s]) reduction(+:local_buf_count[:c + 1])
        for (int i = 0; i < local_size; i++) {
            //#pragma omp atomic
            //local[cabinet_doc[i]]++;
            local_buf_count[cabinet_doc[i]]++;
            
            for (int j = 0; j < s; j++) {
                //#pragma omp atomic
                //local[cabinet_doc[i] * s + j] += matrix[local_start + i][j];
                local_buf_cabinet_sub[cabinet_doc[i] * s + j] += matrix[local_start + i][j];
            }
        }
    }
    /*
    else {
        #pragma omp for
        for (int i = 0; i < local_size; i++) {
            #pragma omp atomic
            local[c * s + cabinet_doc[i]]++;
            
            for (int j = 0; j < s; j++) {
                #pragma omp atomic
                local[cabinet_doc[i] * s + j] += matrix[local_start + i][j];
            }
        }
    }
    */

    #pragma omp single 
    {
    //MPI_Allreduce(local, global, c * s + c, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_buf_count, global_buf_count, c, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_buf_cabinet_sub, global_buf_cabinet_sub, c * s, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    }

    // divide by count
    #pragma omp for schedule(static)//schedule(dynamic) //schedule(static)
    for (int i = 0; i < c; i++) {

        if (global_buf_count[i] == 0) {
            continue;
        }

        double inv = 1.0 / global_buf_count[i];

        //#pragma omp simd
        for (int j = 0; j < s; j++) {
            //global[i * s + j] *= inv;
            global_buf_cabinet_sub[i * s + j] *= inv;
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
    int *displs = malloc(p * sizeof(int));

    int *cabinet_doc = malloc(local_size * sizeof(int));

    double *cabinet_sub_count = malloc((c * s + c + 1) * sizeof(double));

    double *local_buf_count = malloc((c + 1) * sizeof(double));
    double *local_buf_cabinet_sub = malloc((c * s) * sizeof(double));
    double *global_buf_cabinet_sub = malloc((c * s) * sizeof(double));
    double *global_buf_count = malloc((c + 1) * sizeof(double));
    //double *local_buf_changed = malloc((c * s + c + 1) * sizeof(double));

    #pragma omp parallel
    {
        #pragma omp for
        for (int i = 0; i < p; i++) {
            recvcounts[i] = BLOCK_SIZE(i, p, d);
            displs[i] = BLOCK_LOW(i, p, d);
        }


        #pragma omp for
        for (int i = 0; i < local_size; i++) {
            cabinet_doc[i] = (local_start + i) % c;
        }
        

        update_centroids(global_buf_cabinet_sub, global_buf_count, local_buf_count, local_buf_cabinet_sub, cabinet_doc, local_start, local_size);

        int iter = 0;
        while (1) {
            
            //new_cab_doc(cabinet_sub_count, local_buf_count, local_buf_cabinet_sub, cabinet_doc, local_start, local_size);
            new_cab_doc(local_buf_count, local_buf_cabinet_sub, global_buf_count, global_buf_cabinet_sub, cabinet_doc, local_start, local_size);
            iter++;
            if (global_buf_count[c] == 0) {
                break;
            }
        }

        #pragma omp single
        if (!id) fprintf(stderr, "iters: %d\n", iter);
    }

    int *cabinet_doc_global = NULL;

    if (!id) 
        cabinet_doc_global = malloc(d * sizeof(int));

    MPI_Gatherv(cabinet_doc, local_size, MPI_INT, cabinet_doc_global, recvcounts, displs, MPI_INT, 0, MPI_COMM_WORLD);

    elapsed_time += MPI_Wtime();
    if (!id) {
        fprintf(stderr, "%.1fs\n", elapsed_time);

        FILE *fout = fopen("output.txt", "w");

        for (int i = 0; i < d; i++) {
            printf("%d\n", cabinet_doc_global[i]);
            fprintf(fout, "%d\n", cabinet_doc_global[i]);
            
        }

        fclose(fout);
    }
    
    //free(local_buf);
    //free(local_buf_changed);

    MPI_Finalize();

    return 0;
}
