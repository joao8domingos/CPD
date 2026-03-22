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

/*
void new_cab_doc(double cabinet_sub[c][s], int *cabinet_doc, int *changed,int local_start, int local_size) {
    int local_changed = 0;

    for (int i = 0; i < local_size; i++) {
        double min_dist = DBL_MAX;
        int best_cab = -1;

        for (int j = 0; j < c; j++) {
            double dist = 0.0;

            for (int k = 0; k < s; k++) {
                double diff = matrix[local_start + i][k] - cabinet_sub[j][k];
                dist += diff * diff;
            }

            if (dist < min_dist) {
                min_dist = dist;
                best_cab = j;
            }
        }

        if (best_cab != cabinet_doc[i]) {
            local_changed = 1;
            cabinet_doc[i] = best_cab;
        }
    }

    MPI_Allreduce(&local_changed, changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
}
*/


void new_cab_doc(double cabinet_sub_count[c * s + c], int *cabinet_doc, int *changed,int local_start, int local_size) {
    int local_changed = 0;

    for (int i = 0; i < local_size; i++) {
        double min_dist = DBL_MAX;
        int best_cab = -1;

        for (int j = 0; j < c; j++) {
            double dist = 0.0;

            for (int k = 0; k < s; k++) {
                double diff = matrix[local_start + i][k] - cabinet_sub_count[j * s + k];
                dist += diff * diff;
            }

            if (dist < min_dist) {
                min_dist = dist;
                best_cab = j;
            }
        }

        if (best_cab != cabinet_doc[i]) {
            local_changed = 1;
            cabinet_doc[i] = best_cab;
        }
    }

    //MPI_Allreduce(&local_changed, changed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    *changed |= local_changed;
}


/*
void update_centroids(double cabinet_sub[c][s], int *cabinet_doc, int *global_count,int local_start, int local_size) {
    int count_cab[c];
    double local_sub[c][s];

    memset(count_cab, 0, c * sizeof(int));
    memset(local_sub, 0, c * s * sizeof(double));

    // sum scores
    for (int i = 0; i < local_size; i++) {
        count_cab[cabinet_doc[i]]++;
        
        for (int j = 0; j < s; j++) {
            local_sub[cabinet_doc[i]][j] += matrix[local_start + i][j];
        }
    }

    MPI_Allreduce(local_sub, cabinet_sub, c * s, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(count_cab, global_count, c, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    // divide by count
    for (int i = 0; i < c; i++) {

        if (global_count[i] == 0) {
            continue;
        }

        double inv = 1.0 / global_count[i];

        for (int j = 0; j < s; j++) {
            cabinet_sub[i][j] *= inv;
        }
    }
}
*/

void update_centroids(double global[c * s + c], double *local, int *cabinet_doc, int local_start, int local_size) {
    //double local[c * s + c];

    memset(local, 0, (c * s + c) * sizeof(double));

    // sum scores
    for (int i = 0; i < local_size; i++) {
        local[c * s + cabinet_doc[i]]++;
        
        for (int j = 0; j < s; j++) {
            local[cabinet_doc[i] * s + j] += matrix[local_start + i][j];
        }
    }

    MPI_Allreduce(local, global, c * s + c, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    // divide by count
    for (int i = 0; i < c; i++) {

        if (global[c * s + i] == 0) {
            continue;
        }

        double inv = 1.0 / global[c *s + i];

        for (int j = 0; j < s; j++) {
            global[i * s + j] *= inv;
        }
    }
}


void update_centroids_changed(double global[c * s + c], double *local, int *cabinet_doc, int local_start, int local_size, int *changed) {
    //double local[c * s + c + 1];

    memset(local, 0, (c * s + c + 1) * sizeof(double));

    local[c * s + c] = *changed;

    // sum scores
    for (int i = 0; i < local_size; i++) {
        local[c * s + cabinet_doc[i]]++;
        
        for (int j = 0; j < s; j++) {
            local[cabinet_doc[i] * s + j] += matrix[local_start + i][j];
        }
    }

    MPI_Allreduce(local, global, c * s + c + 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    // divide by count
    for (int i = 0; i < c; i++) {

        if (global[c * s + i] == 0) {
            continue;
        }

        double inv = 1.0 / global[c *s + i];

        for (int j = 0; j < s; j++) {
            global[i * s + j] *= inv;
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
    //double exec_time = 0.0;
    double elapsed_time = 0.0;

    read_file(file);

    //exec_time = -omp_get_wtime();

    MPI_Barrier(MPI_COMM_WORLD);
    elapsed_time = -MPI_Wtime();

    int local_start = BLOCK_LOW(id, p, d);
    int local_size  = BLOCK_SIZE(id, p, d);

    int *recvcounts = malloc(p * sizeof(int));
    int *displs = malloc(p * sizeof(int));

    for (int i = 0; i < p; i++) {
        recvcounts[i] = BLOCK_SIZE(i, p, d);
        displs[i] = BLOCK_LOW(i, p, d);
    }

    int *cabinet_doc = malloc(local_size * sizeof(int));

    for (int i = 0; i < local_size; i++) {
        cabinet_doc[i] = (local_start + i) % c;
    }

    //double cabinet_sub[c][s];

    //determine_cab_doc(cabinet_sub, cabinet_doc);

    //int global_count[c];
    //double cabinet_sub_count[c * s + c];
    double *cabinet_sub_count = malloc((c * s + c + 1) * sizeof(double));

    double *local_buf = malloc((c * s + c) * sizeof(double));
    double *local_buf_changed = malloc((c * s + c + 1) * sizeof(double));

    //update_centroids(cabinet_sub, cabinet_doc, global_count,local_start, local_size);
    update_centroids(cabinet_sub_count, local_buf, cabinet_doc, local_start, local_size);

    int changed = 1;

    while (1) {
        changed = 0;
        
        //new_cab_doc(cabinet_sub, cabinet_doc, &changed,local_start, local_size);
        new_cab_doc(cabinet_sub_count, cabinet_doc, &changed, local_start, local_size);

        /*
        if (!changed) {
            break;
        }
        */

        //update_centroids(cabinet_sub, cabinet_doc, global_count,local_start, local_size);
        update_centroids_changed(cabinet_sub_count, local_buf_changed, cabinet_doc, local_start, local_size, &changed);

        if (cabinet_sub_count[c * s + c] == 0) {
            break;
        }
    }

    int *cabinet_doc_global = NULL;

    if (!id) 
        cabinet_doc_global = malloc(d * sizeof(int));

    MPI_Gatherv(cabinet_doc, local_size, MPI_INT, cabinet_doc_global, recvcounts, displs, MPI_INT, 0, MPI_COMM_WORLD);

    //exec_time += omp_get_wtime();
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
    
    free(local_buf);
    free(local_buf_changed);

    MPI_Finalize();

    return 0;
}
