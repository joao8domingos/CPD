#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>
#include <float.h>
#include <mpi.h>

#define MAX_LINE 65536
#define MAX_SIZE_CAB 9000
#define MAX_SIZE_SUB 200

int c, d, s;
double **matrix;
int initial_doc;
int last_doc;
int local_d;

void read_file(char *file, int me, int nprocs)
{
    FILE *f = fopen(file, "r");
    
    if (f == NULL)
    {
        printf("Error opening file\n");
        exit(1);
    }
    
    char line[MAX_LINE];
    
    if (me == 0)
    {
        if (fgets(line, MAX_LINE, f) != NULL)
        {
            char *cab = strtok(line, " ");
            char *doc = strtok(NULL, " ");
            char *sub = strtok(NULL, " ");
            
            c = atoi(cab);
            d = atoi(doc);
            s = atoi(sub);
        }
    }
    
    MPI_Bcast(&c, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&d, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&s, 1, MPI_INT, 0, MPI_COMM_WORLD);
    
    initial_doc = me * d / nprocs;
    last_doc = ((me + 1) * d) / nprocs - 1;
    local_d = last_doc - initial_doc + 1;
    
    matrix = malloc(local_d * sizeof(double *));
    matrix[0] = malloc(local_d * s * sizeof(double));
    for (int i = 1; i < local_d; i++)
    {
        matrix[i] = matrix[0] + i * s;
    }
    
    rewind(f);
    
    fgets(line, MAX_LINE, f);
    
    int count = 0;
    while (fgets(line, MAX_LINE, f) != NULL)
    {
        char *id_str = strtok(line, " ");
        int id_int = atoi(id_str);
        
        
        if (id_int >= initial_doc && id_int <= last_doc)
        {
            int local_idx = id_int - initial_doc;
            for (int i = 0; i < s; i++)
            {
                char *score_s = strtok(NULL, " ");
                double score = atof(score_s);
                matrix[local_idx][i] = score;
            }
        }
        count++;
    }
    
    fclose(f);
}

void new_cab_doc(double cabinet_sub[c][s], int cabinet_doc[d], int *changed)
{
#pragma omp single
    {
        *changed = 0;
    }

#pragma omp for reduction(| : changed[0]) schedule(guided)
    for (int i = 0; i < local_d; i++)
    {
        double *doc = matrix[i];

        double min_dist = DBL_MAX;
        int best_cab = -1;

        for (int j = 0; j < c; j++)
        {
            double *cab = cabinet_sub[j];
            double dist = 0.0;

#pragma omp simd reduction(+ : dist)
            for (int k = 0; k < s; k++)
            {
                double diff = doc[k] - cab[k];
                dist += diff * diff;
            }

            if (dist < min_dist)
            {
                min_dist = dist;
                best_cab = j;
            }
        }

        int global_idx = initial_doc + i;
        if (best_cab != cabinet_doc[global_idx])
        {
            cabinet_doc[global_idx] = best_cab;
            *changed = 1;
        }
    }

#pragma omp single
    {
        int temp = changed[0];
        MPI_Allreduce(&temp, changed, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
    }
}

void update_centroids(double cabinet_sub[c][s], int cabinet_doc[d], double *send_buffer, double *recv_buffer)
{
    int total_size = c + c * s;

    if (c * s < MAX_SIZE_CAB * MAX_SIZE_SUB)
    {
#pragma omp for reduction(+ : send_buffer[ : total_size])
        for (int i = 0; i < local_d; i++)
        {
            double *doc = matrix[i];
            int global_idx = initial_doc + i;
            int cab = cabinet_doc[global_idx];
            send_buffer[cab]++;

            for (int j = 0; j < s; j++)
            {
                send_buffer[c + cab * s + j] += doc[j];
            }
        }
    }
    else
    {
#pragma omp for
        for (int i = 0; i < local_d; i++)
        {
            double *doc = matrix[i];
            int global_idx = initial_doc + i;
            int cab = cabinet_doc[global_idx];
#pragma omp atomic
            send_buffer[cab]++;

            for (int j = 0; j < s; j++)
            {
#pragma omp atomic
                send_buffer[c + cab * s + j] += doc[j];
            }
        }
    }

#pragma omp single
    {
        MPI_Allreduce(send_buffer, recv_buffer, total_size, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        memset(send_buffer, 0, total_size * sizeof(double));
    }

#pragma omp for schedule(static)
    for (int i = 0; i < c; i++)
    {
        if (recv_buffer[i] == 0)
            continue;
        double inv = 1.0 / recv_buffer[i];
#pragma omp simd
        for (int j = 0; j < s; j++)
        {
            cabinet_sub[i][j] = recv_buffer[c + i * s + j] * inv;
        }
    }
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int me, nprocs;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);

    if (argc < 2)
    {
        fprintf(stderr, "Usage: %s <input_file>\n", argv[0]);
        exit(1);
    }

    char *file = argv[1];
    double exec_time = 0.0;

    read_file(file, me, nprocs);

    MPI_Barrier(MPI_COMM_WORLD);
    exec_time = -MPI_Wtime();

    if (nprocs == 0)
    {
        fprintf(stderr, "No process found \n");
        exit(1);
    }

    int *cabinet_doc = malloc(d * sizeof(int));
    double (*cabinet_sub)[s] = calloc(c * s, sizeof(double));

    int total_size = c + c * s;
    double *send_buffer = calloc(total_size, sizeof(double));
    double *recv_buffer = malloc(total_size * sizeof(double));

    int changed = 1;

#pragma omp parallel
    {
#pragma omp for
        for (int i = 0; i < local_d; i++)
        {
            int global_idx = initial_doc + i;
            cabinet_doc[global_idx] = global_idx % c;
        }

        update_centroids(cabinet_sub, cabinet_doc, send_buffer, recv_buffer);

        while (1)
        {
            new_cab_doc(cabinet_sub, cabinet_doc, &changed);

            if (!changed)
                break;

            update_centroids(cabinet_sub, cabinet_doc, send_buffer, recv_buffer);
        }
    }

    int size = local_d;
    int *size_total = NULL;
    int *offset = NULL;
    int *global_result = NULL;

    if (me == 0)
    {
        global_result = malloc(d * sizeof(int));
        size_total = malloc(nprocs * sizeof(int));
        offset = malloc(nprocs * sizeof(int));

        for (int i = 0; i < nprocs; i++)
        {
            offset[i] = i * d / nprocs;
            int end = ((i + 1) * d) / nprocs - 1;
            size_total[i] = end - offset[i] + 1;
        }
    }

    MPI_Gatherv(cabinet_doc + initial_doc, size, MPI_INT,
                global_result, size_total, offset, MPI_INT, 0, MPI_COMM_WORLD);

    exec_time += MPI_Wtime();

    if (me == 0)
    {
        fprintf(stderr, "%.1fs\n", exec_time);
        FILE *fout = fopen("output.txt", "w");
        for (int i = 0; i < d; i++)
        {
            fprintf(fout, "%d\n", global_result[i]);
        }
        fclose(fout);

        free(size_total);
        free(offset);
        free(global_result);
    }

    free(cabinet_doc);
    free(cabinet_sub);
    free(send_buffer);
    free(recv_buffer);
    free(matrix[0]);
    free(matrix);

    MPI_Finalize();

    return 0;
}